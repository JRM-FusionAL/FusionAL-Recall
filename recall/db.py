"""SQLite persistence layer for FusionAL Recall."""

from __future__ import annotations

import hashlib
import math
import os
import sqlite3
import struct
import threading
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from .models import Issue, QueryResult


def content_hash(title: str, symptoms: str, root_cause: str) -> str:
    """Stable id for a diagnosis. Whitespace and case do not make a new issue.

    ``fix`` is deliberately excluded: a second writeup of the same diagnosis
    is the same entry. Callers that need a new SI-ID must change the diagnosis.
    """

    def norm(value: str | None) -> str:
        return " ".join((value or "").casefold().split())

    material = "\n".join((norm(title), norm(symptoms), norm(root_cause)))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


_ISSUE_COLUMNS = (
    "si_id, title, symptoms, root_cause, fix, source, tags, verified_at, "
    "created_at, tier, embedding, notion_page_id, notion_edited_at, "
    "notion_sync_pending, content_hash"
)
_ISSUE_PLACEHOLDERS = ",".join("?" * 15)


class RecallDB:
    """Thin SQLite wrapper — no ORM, just raw SQL + struct-packed float32 blobs."""

    def __init__(self, db_path: str | Path) -> None:
        self._path = Path(db_path)
        # One connection is shared across requests. The lock serializes use of
        # that connection; isolation_level=None lets BEGIN IMMEDIATE be the
        # only transaction, so id allocation and insert commit together.
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self._path),
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._restrict_permissions()

    def _restrict_permissions(self) -> None:
        """Owner read/write only. :memory: has no file to chmod."""
        if str(self._path) == ":memory:":
            return
        os.chmod(self._path, 0o600)

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS issues (
                si_id       TEXT PRIMARY KEY,
                title       TEXT NOT NULL,
                symptoms    TEXT NOT NULL DEFAULT '',
                root_cause  TEXT NOT NULL DEFAULT '',
                fix         TEXT NOT NULL DEFAULT '',
                source      TEXT NOT NULL DEFAULT '',
                tags        TEXT NOT NULL DEFAULT '',
                verified_at TEXT,
                created_at  TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                tier        TEXT NOT NULL DEFAULT 'personal',
                embedding   BLOB
            );
            CREATE INDEX IF NOT EXISTS idx_tier ON issues(tier);
            CREATE INDEX IF NOT EXISTS idx_created ON issues(created_at DESC);
            """
        )
        # Additive migration for Notion sync — SQLite can't ADD COLUMN ... UNIQUE,
        # so uniqueness comes from a separate index (multiple NULLs allowed).
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(issues)")}
        if "notion_page_id" not in cols:
            self._conn.execute("ALTER TABLE issues ADD COLUMN notion_page_id TEXT")
        if "notion_edited_at" not in cols:
            self._conn.execute("ALTER TABLE issues ADD COLUMN notion_edited_at TEXT")
        if "notion_sync_pending" not in cols:
            self._conn.execute("ALTER TABLE issues ADD COLUMN notion_sync_pending INTEGER NOT NULL DEFAULT 0")
        # Re-read columns: the ALTERs above are not in the first snapshot.
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(issues)")}
        if "content_hash" not in cols:
            # Additive only. Existing rows keep every column they already had;
            # the hash is filled in below and stays NULL until that UPDATE.
            self._conn.execute("ALTER TABLE issues ADD COLUMN content_hash TEXT")
        self._conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_notion_page ON issues(notion_page_id)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_content_hash ON issues(content_hash)"
        )
        self._backfill_content_hashes()
        self._conn.commit()

    def _backfill_content_hashes(self) -> None:
        """Fill content_hash on rows that predate the column. No other field is written."""
        rows = self._conn.execute(
            "SELECT si_id, title, symptoms, root_cause FROM issues WHERE content_hash IS NULL"
        ).fetchall()
        for row in rows:
            self._conn.execute(
                "UPDATE issues SET content_hash = ? WHERE si_id = ? AND content_hash IS NULL",
                (
                    content_hash(row["title"], row["symptoms"], row["root_cause"]),
                    row["si_id"],
                ),
            )

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def _issue_values(self, issue: Issue, digest: str, *, pending: bool | None = None) -> tuple:
        flag = issue.notion_sync_pending if pending is None else pending
        return (
            issue.si_id,
            issue.title,
            issue.symptoms,
            issue.root_cause,
            issue.fix,
            issue.source,
            ",".join(issue.tags),
            issue.verified_at,
            issue.created_at.isoformat(),
            issue.tier,
            issue.embedding,
            issue.notion_page_id,
            issue.notion_edited_at,
            1 if flag else 0,
            digest,
        )

    def insert_issue(self, issue: Issue) -> None:
        """Upsert a row that already has an SI-ID (migration and Notion pull).

        Notion sync updates an existing page in place, so this path still
        replaces. New local IDs go through :meth:`insert_allocated`, which
        uses a plain INSERT.
        """
        digest = content_hash(issue.title, issue.symptoms, issue.root_cause)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if issue.notion_page_id:
                    # A Notion page is ONE issue even when its derived si_id changes
                    # (e.g. N-<hex> re-keyed to SI-113 after its title gains the ID):
                    # drop the stale row under the old key so pages never twin.
                    self._conn.execute(
                        "DELETE FROM issues WHERE notion_page_id = ? AND si_id != ?",
                        (issue.notion_page_id, issue.si_id),
                    )
                self._conn.execute(
                    f"INSERT OR REPLACE INTO issues ({_ISSUE_COLUMNS}) "
                    f"VALUES ({_ISSUE_PLACEHOLDERS})",
                    self._issue_values(issue, digest),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def insert_allocated(self, issue: Issue) -> tuple[str, bool]:
        """Insert a new local issue, or return the existing SI-ID when the diagnosis matches.

        The hash lookup, ID allocation, and INSERT run in one ``BEGIN IMMEDIATE``
        transaction. The INSERT is not ``OR REPLACE``: a collided SI-ID raises
        ``sqlite3.IntegrityError`` instead of overwriting the other row.

        Returns ``(si_id, created)``. ``created`` is False when ``content_hash``
        already belongs to a row; that row is left unchanged.
        """
        digest = content_hash(issue.title, issue.symptoms, issue.root_cause)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT si_id FROM issues WHERE content_hash = ? "
                    "ORDER BY created_at, si_id LIMIT 1",
                    (digest,),
                ).fetchone()
                if existing:
                    found = existing["si_id"]
                    self._conn.rollback()
                    return found, False
                si_id = f"SI-{self._next_si_number():03d}"
                stored = issue.model_copy(
                    update={"si_id": si_id, "notion_sync_pending": True}
                )
                self._conn.execute(
                    f"INSERT INTO issues ({_ISSUE_COLUMNS}) VALUES ({_ISSUE_PLACEHOLDERS})",
                    self._issue_values(stored, digest, pending=True),
                )
                self._conn.commit()
                return si_id, True
            except Exception:
                self._conn.rollback()
                raise

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_issue_by_id(self, si_id: str) -> Optional[Issue]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM issues WHERE si_id = ?", (si_id,)
            ).fetchone()
            return self._row_to_issue(row) if row else None

    def list_recent_issues(
        self, n: int = 10, tier: Optional[str] = None
    ) -> List[Issue]:
        with self._lock:
            if tier:
                rows = self._conn.execute(
                    "SELECT * FROM issues WHERE tier = ? ORDER BY created_at DESC LIMIT ?",
                    (tier, n),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM issues ORDER BY created_at DESC LIMIT ?", (n,)
                ).fetchall()
            return [self._row_to_issue(r) for r in rows]

    def search_by_embedding(
        self, embedding_bytes: bytes, limit: int = 5, tier: Optional[str] = None
    ) -> List[QueryResult]:
        """Return issues ranked by cosine similarity to *embedding_bytes*."""
        query_vec = self._unpack(embedding_bytes)

        with self._lock:
            if tier:
                rows = self._conn.execute(
                    "SELECT * FROM issues WHERE tier = ? AND embedding IS NOT NULL", (tier,)
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM issues WHERE embedding IS NOT NULL"
                ).fetchall()
            # Copy fields while the shared connection is still ours. sqlite3.Row
            # does not survive another thread using this connection.
            copied = [
                (
                    self._cosine_similarity(query_vec, self._unpack(bytes(row["embedding"]))),
                    row["si_id"],
                    row["title"],
                    row["symptoms"],
                    row["root_cause"],
                    row["fix"],
                    row["source"] or "",
                    [t for t in row["tags"].split(",") if t],
                    row["tier"],
                    row["verified_at"],
                )
                for row in rows
            ]
        copied.sort(key=lambda item: item[0], reverse=True)
        return [
            QueryResult(
                si_id=si_id,
                title=title,
                symptoms=symptoms,
                root_cause=root_cause,
                fix=fix,
                source=source,
                tags=tags,
                similarity=round(sim, 4),
                tier=tier_name,
                verified_at=verified_at,
            )
            for sim, si_id, title, symptoms, root_cause, fix, source, tags, tier_name, verified_at
            in copied[:limit]
        ]

    def _next_si_number(self) -> int:
        """Next SI- sequence integer. Caller must hold the write transaction.

        Numeric MAX over SI- rows only: lexicographic DESC rewinds at
        SI-1000 ("SI-999" sorts above it), and N-/PI- rows must never
        feed the counter.
        """
        row = self._conn.execute(
            "SELECT MAX(CAST(substr(si_id, 4) AS INTEGER)) AS n "
            "FROM issues WHERE si_id LIKE 'SI-%'"
        ).fetchone()
        return (row["n"] or 0) + 1

    def next_si_id(self) -> str:
        """Return the next available SI-XXX identifier."""
        with self._lock:
            return f"SI-{self._next_si_number():03d}"

    def count(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM issues").fetchone()[0]

    def notion_sync_state(self) -> dict[str, str]:
        """Map notion_page_id -> notion_edited_at for all Notion-linked rows."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT notion_page_id, notion_edited_at FROM issues"
                " WHERE notion_page_id IS NOT NULL"
            ).fetchall()
            return {r["notion_page_id"]: r["notion_edited_at"] or "" for r in rows}

    def get_issue_by_notion_page(self, page_id: str) -> Optional[Issue]:
        """Return the local row linked to a Notion page, if any."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM issues WHERE notion_page_id = ?", (page_id,)
            ).fetchone()
            return self._row_to_issue(row) if row else None

    def unsynced_issues(self) -> List[Issue]:
        """Return new local-first issues explicitly awaiting Notion sync."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM issues WHERE notion_sync_pending = 1 AND notion_page_id IS NULL "
                "ORDER BY created_at"
            ).fetchall()
            return [self._row_to_issue(r) for r in rows]

    def link_notion_page(self, si_id: str, page_id: str, edited_at: str = "") -> None:
        """Record the Notion mirror link after an async push succeeds."""
        with self._lock:
            self._conn.execute(
                "UPDATE issues SET notion_page_id = ?, notion_edited_at = ?, notion_sync_pending = 0 "
                "WHERE si_id = ?",
                (page_id, edited_at or None, si_id),
            )

    def mark_notion_sync_pending(self, si_id: str) -> None:
        """Mark a newly-created local issue for the next sync cadence."""
        with self._lock:
            self._conn.execute(
                "UPDATE issues SET notion_sync_pending = 1 WHERE si_id = ?", (si_id,)
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _unpack(blob: bytes) -> tuple[float, ...]:
        n = len(blob) // 4
        return struct.unpack(f"{n}f", blob)

    @staticmethod
    def _cosine_similarity(a: tuple[float, ...], b: tuple[float, ...]) -> float:
        if len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        mag_a = math.sqrt(sum(x * x for x in a))
        mag_b = math.sqrt(sum(x * x for x in b))
        if mag_a == 0 or mag_b == 0:
            return 0.0
        return dot / (mag_a * mag_b)

    def _row_to_issue(self, row: sqlite3.Row) -> Issue:
        tags = [t for t in row["tags"].split(",") if t]
        created = row["created_at"]
        if isinstance(created, str):
            try:
                created = datetime.fromisoformat(created)
            except ValueError:
                created = datetime.utcnow()
        return Issue(
            si_id=row["si_id"],
            title=row["title"],
            symptoms=row["symptoms"],
            root_cause=row["root_cause"],
            fix=row["fix"],
            source=row["source"] or "",
            tags=tags,
            verified_at=row["verified_at"],
            created_at=created,
            tier=row["tier"],
            embedding=bytes(row["embedding"]) if row["embedding"] else None,
            notion_page_id=row["notion_page_id"],
            notion_edited_at=row["notion_edited_at"],
            notion_sync_pending=bool(row["notion_sync_pending"]),
        )
