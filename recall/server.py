"""FusionAL Recall — MCP server entry point."""

from __future__ import annotations

import hmac
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Optional

from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer

load_dotenv()

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------

DB_PATH = os.getenv("RECALL_DB_PATH", "./recall.db")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
DEFAULT_TIER = os.getenv("DEFAULT_TIER", "personal")
SOLVED_ISSUES_PATH = os.getenv("SOLVED_ISSUES_PATH", None)
HOST = os.getenv("RECALL_HOST", "127.0.0.1")
PORT = int(os.getenv("RECALL_PORT", "8107"))
NOTION_TOKEN = os.getenv("NOTION_TOKEN")
NOTION_DATA_SOURCE_ID = os.getenv(
    "NOTION_DATA_SOURCE_ID", "836a9fe2-738d-4fdf-90a5-4364e1b36f1f"
)
NOTION_SYNC_INTERVAL = int(os.getenv("NOTION_SYNC_INTERVAL", "3600"))

# ------------------------------------------------------------------
# Singletons (initialised lazily on first request so tests can inject mocks)
# ------------------------------------------------------------------

_db: "RecallDB | None" = None
_engine: "EmbeddingEngine | None" = None


def get_db():
    global _db
    if _db is None:
        from .db import RecallDB
        _db = RecallDB(DB_PATH)
    return _db


def get_engine():
    global _engine
    if _engine is None:
        from .embeddings import EmbeddingEngine
        _engine = EmbeddingEngine(EMBEDDING_MODEL)
    return _engine


_notion: "NotionClient | None" = None


def get_notion():
    """NotionClient singleton, or None when NOTION_TOKEN is unset."""
    global _notion
    if _notion is None and NOTION_TOKEN:
        from .notion_sync import NotionClient
        _notion = NotionClient(NOTION_TOKEN, NOTION_DATA_SOURCE_ID)
    return _notion


# ------------------------------------------------------------------
# MCP app (mcp 2.x API — FastMCP renamed to MCPServer; host/port are
# serving options, passed to streamable_http_app()/uvicorn, not here)
# ------------------------------------------------------------------

app = MCPServer("fusional-recall")


@app.tool()
def recall(
    query: str,
    tier: Optional[str] = None,
    limit: int = 5,
) -> str:
    """Semantic search over the SOLVED-ISSUES registry.

    Args:
        query: Natural-language description of the error or situation.
        tier:  Filter by access tier — 'personal', 'project', or 'public'.
               Omit to search all tiers.
        limit: Maximum results to return (default 5).

    Returns:
        A labeled text block of matching issues ranked by cosine
        similarity. The labeled header is deliberate (BRIDGE,
        arXiv:2611.22179): retrieved rules presented under a labeled
        header are applied far more reliably than raw records, so
        matches are rendered as verified fixes to apply, not bare JSON.
    """
    db = get_db()
    engine = get_engine()
    blob = engine.embed(query)
    results = db.search_by_embedding(blob, limit=limit, tier=tier)
    return _render_recall_results(query, results)


def _render_recall_results(query: str, results: list) -> str:
    """Render recall matches as a labeled block for the reading model."""
    if not results:
        return (
            "VERIFIED SOLVED ISSUES \u2014 no match in the registry for "
            f'"{query}". Diagnose fresh, and log the fix with remember() '
            "once it is solved."
        )
    lines = [
        "VERIFIED SOLVED ISSUES \u2014 apply the documented fix before re-diagnosing.",
        f'{len(results)} match(es) for "{query}", ranked by similarity:',
        "",
    ]
    for r in results:
        lines.append(f"[{r.si_id}] {r.title} (similarity {r.similarity:.2f})")
        lines.append(f"Symptoms: {r.symptoms}")
        lines.append(f"Root cause: {r.root_cause}")
        lines.append(f"Fix: {r.fix}")
        meta = f"Tier: {r.tier}"
        if r.tags:
            meta += f" | Tags: {', '.join(r.tags)}"
        if r.source:
            meta += f" | Source: {r.source}"
        lines.append(meta)
        lines.append("")
    return "\n".join(lines).rstrip()


@app.tool()
def remember(
    title: str,
    symptoms: str,
    root_cause: str,
    fix: str,
    source: str = "",
    tags: list[str] | None = None,
    tier: str = "personal",
) -> dict:
    """Log a new solved issue to the registry and assign the next SI-ID.

    Args:
        title:      One-line summary of the issue.
        symptoms:   What the agent observed.
        root_cause: What was actually wrong.
        fix:        Exact steps that resolved the issue.
        source:     Optional — session name, repo, or ticket reference.
        tags:       Optional list of searchable labels.
        tier:       Access tier — 'personal' (default), 'project', or 'public'.

    Returns:
        RememberResult with the new SI-ID and confirmation message.
    """
    from .models import Issue, RememberResult

    db = get_db()
    engine = get_engine()

    si_id = db.next_si_id()
    blob = engine.embed(f"{title} {symptoms} {root_cause}")

    # Local-first by design. Agents must not spend a request round-trip on
    # Notion: recall.db is the operational index, and the sync cadence pushes
    # unsynced rows to Notion asynchronously. This also means a Notion outage
    # cannot delay or block logging a solved issue.
    notion_page_id: str | None = None

    issue = Issue(
        si_id=si_id,
        title=title,
        symptoms=symptoms,
        root_cause=root_cause,
        fix=fix,
        source=source,
        tags=tags or [],
        created_at=datetime.now(timezone.utc),
        tier=tier,
        embedding=blob,
        notion_page_id=notion_page_id,
    )
    db.insert_issue(issue)
    db.mark_notion_sync_pending(si_id)

    result = RememberResult(
        si_id=si_id,
        title=title,
        created_at=issue.created_at,
        tier=tier,
        message=f"Logged {si_id}: {title} — queued for Notion sync",
        # Always "pending" here: the Notion write is deliberately deferred to
        # the sync cadence, so it has not happened yet and saying so is the
        # honest answer. The previous field reported `notion_synced: false`
        # on every successful call, which reads as a failed write rather than
        # a deferred one — see the note on RememberResult.notion_sync.
        notion_sync="pending",
    )
    return result.model_dump()


@app.tool()
def list_recent(n: int = 10, tier: Optional[str] = None) -> list[dict]:
    """List the N most recently added issues (default 10).

    Args:
        n:    Number of issues to return.
        tier: Optional tier filter.

    Returns:
        List of Issue dicts ordered newest-first.
    """
    db = get_db()
    issues = db.list_recent_issues(n=n, tier=tier)
    return [
        i.model_dump(exclude={"embedding"})
        for i in issues
    ]


@app.tool()
def verify(si_id: str) -> dict:
    """Retrieve a specific issue by its SI-ID and confirm it exists.

    Args:
        si_id: Identifier such as 'SI-001'.

    Returns:
        The full Issue record, or an error dict if not found.
    """
    db = get_db()
    issue = db.get_issue_by_id(si_id)
    if issue is None:
        return {"error": f"{si_id} not found in registry"}
    return issue.model_dump(exclude={"embedding"})


@app.tool()
def get(si_id: str) -> dict:
    """Alias for verify — fetch a single issue by SI-ID.

    Args:
        si_id: Identifier such as 'SI-007'.

    Returns:
        The full Issue record, or an error dict if not found.
    """
    return verify(si_id)


# ------------------------------------------------------------------
# Startup — run migration
# ------------------------------------------------------------------

def _on_startup() -> None:
    """Seed from SOLVED-ISSUES.md if empty, then sync from Notion (canonical)."""
    from .migrate import migrate_issues
    db = get_db()
    engine = get_engine()
    inserted = migrate_issues(db, engine, SOLVED_ISSUES_PATH)
    if inserted:
        log.info("startup: migrated %d issues from %s", inserted, SOLVED_ISSUES_PATH)

    client = get_notion()
    if client is not None:
        from .notion_sync import sync_from_notion, sync_to_notion
        synced = sync_from_notion(db, engine, client)
        pushed = sync_to_notion(db, client)
        log.info("startup: notion sync pulled %d issue(s), pushed %d local issue(s)", synced, pushed)
    else:
        log.info("startup: NOTION_TOKEN not set, notion sync disabled")
    log.info("startup: DB ready with %d issues", db.count())


def _start_sync_thread() -> None:
    """Hourly background re-sync from Notion (daemon thread; failures logged)."""
    client = get_notion()
    if client is None or NOTION_SYNC_INTERVAL <= 0:
        return
    import threading
    import time

    def _loop() -> None:
        from .notion_sync import sync_from_notion, sync_to_notion
        while True:
            time.sleep(NOTION_SYNC_INTERVAL)
            try:
                db = get_db()
                sync_from_notion(db, get_engine(), client)
                sync_to_notion(db, client)
            except Exception as exc:  # never kill the thread
                log.warning("background notion sync failed: %s", exc)

    threading.Thread(target=_loop, daemon=True, name="notion-sync").start()


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

from starlette.requests import Request
from starlette.responses import JSONResponse


@app.custom_route("/health", methods=["GET"])
async def health_check(request: Request) -> JSONResponse:
    """Simple health check endpoint for monitoring."""
    return JSONResponse({"status": "ok"})


class ApiKeyMiddleware:
    """Pure-ASGI shared-secret gate for every HTTP request.

    Accepts ``Authorization: Bearer <key>`` or ``X-API-Key: <key>``. Anything
    else gets a 401 JSON response before the request reaches the MCP app, so no
    tool, DB, embedding or Notion code can run. Lifespan scopes pass through.
    """

    def __init__(self, app, api_key: str) -> None:
        if not api_key:
            raise ValueError("ApiKeyMiddleware requires a non-empty api_key")
        self.app = app
        self._key = api_key.encode("utf-8")

    @staticmethod
    def _is_health_probe(scope) -> bool:
        """Only GET with the exact path /health skips the key (HUD/compose probes)."""
        return scope.get("method") == "GET" and scope.get("path") == "/health"

    def _authorized(self, scope) -> bool:
        presented: list[bytes] = []
        for name, value in scope.get("headers", []):
            if name == b"x-api-key":
                presented.append(value.strip())
            elif name == b"authorization":
                scheme, _, token = value.partition(b" ")
                if scheme.lower() == b"bearer":
                    presented.append(token.strip())
        # Check every candidate (no early exit on the first match) in constant time.
        ok = False
        for cand in presented:
            ok |= hmac.compare_digest(cand, self._key)
        return ok

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return
        if scope["type"] == "http" and (
            self._is_health_probe(scope) or self._authorized(scope)
        ):
            await self.app(scope, receive, send)
            return
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        response = JSONResponse(
            {"error": "unauthorized"},
            status_code=401,
            headers={"WWW-Authenticate": "Bearer"},
        )
        await response(scope, receive, send)


def get_api_key() -> str:
    """Return RECALL_API_KEY, or exit with a clear error if unset/empty."""
    key = os.getenv("RECALL_API_KEY", "").strip()
    if not key:
        sys.exit(
            "FATAL: RECALL_API_KEY is not set. Recall's HTTP server requires a "
            "shared secret on every request; set RECALL_API_KEY to a long random "
            "value and send it as 'Authorization: Bearer <key>' or 'X-API-Key: <key>'."
        )
    return key


def build_http_app(api_key: str):
    """The streamable-HTTP ASGI app with the API-key gate in front of it."""
    starlette_app = app.streamable_http_app(host=HOST)
    starlette_app.add_middleware(ApiKeyMiddleware, api_key=api_key)
    return starlette_app


def main() -> None:  # pragma: no cover
    api_key = get_api_key()  # fail closed before touching DB or Notion
    _on_startup()
    _start_sync_thread()
    import uvicorn

    uvicorn.run(
        build_http_app(api_key),
        host=HOST,
        port=PORT,
        log_level=app.settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
