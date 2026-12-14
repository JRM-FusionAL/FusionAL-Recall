"""Docker and repo-hygiene checks from the QA review.

These assert the compose contract, the image build context, and that backup
files cannot be committed. They do not start a container.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _docker_compose_available() -> bool:
    """True when the docker binary exists and the compose plugin answers."""
    docker = shutil.which("docker")
    if docker is None:
        return False
    try:
        completed = subprocess.run(
            [docker, "compose", "version"],
            capture_output=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0


requires_docker_compose = pytest.mark.skipif(
    not _docker_compose_available(),
    reason="docker compose is not available",
)


def test_stale_compose_override_is_gone():
    """docker-compose.yaml is the older file and must not shadow docker-compose.yml."""
    assert not (ROOT / "docker-compose.yaml").exists()
    assert (ROOT / "docker-compose.yml").is_file()


def test_compose_file_requires_api_key_and_passes_notion_token():
    text = (ROOT / "docker-compose.yml").read_text()
    assert "RECALL_API_KEY" in text
    assert "${RECALL_API_KEY:?" in text or "env_file:" in text
    assert "NOTION_TOKEN" in text


@requires_docker_compose
def test_compose_config_fails_fast_without_api_key():
    env = os.environ.copy()
    env.pop("RECALL_API_KEY", None)
    result = subprocess.run(
        ["docker", "compose", "--env-file", "/dev/null", "config"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0, result.stdout
    combined = result.stdout + result.stderr
    assert "RECALL_API_KEY" in combined


@requires_docker_compose
def test_compose_config_passes_api_key_and_notion_token():
    env = os.environ.copy()
    env["RECALL_API_KEY"] = "compose-test-key"
    env["NOTION_TOKEN"] = "compose-test-token"
    result = subprocess.run(
        ["docker", "compose", "--env-file", "/dev/null", "config"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "compose-test-key" in result.stdout
    assert "compose-test-token" in result.stdout


def test_dockerignore_excludes_secrets_and_local_data():
    path = ROOT / ".dockerignore"
    assert path.is_file()
    text = path.read_text()
    for token in (
        ".env",
        ".venv",
        "*.db",
        ".git",
        "__pycache__",
        ".pytest_cache",
        "*.bak-*",
    ):
        assert token in text, token


def test_readme_docker_run_passes_api_key_and_notion_token():
    readme = (ROOT / "README.md").read_text()
    start = readme.index("docker run")
    block = readme[start : start + 700]
    assert "RECALL_API_KEY" in block
    assert "NOTION_TOKEN" in block


def test_gitignore_covers_bak_files_and_databases():
    text = (ROOT / ".gitignore").read_text()
    assert "*.bak-*" in text
    assert "*.db" in text


def test_no_bak_files_are_tracked():
    tracked = subprocess.check_output(
        ["git", "ls-files", "*.bak-*", "*bak-*"],
        cwd=ROOT,
        text=True,
    )
    assert tracked.strip() == ""
    stray = [
        p
        for p in ROOT.rglob("*bak-*")
        if ".venv" not in p.parts and ".git" not in p.parts
    ]
    assert stray == []
