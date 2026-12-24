"""Shared fixtures for agent, workspace, and MCP tests."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from local_agent.config import repo_root

_EMAIL_ENV = (
    "LOCAL_AGENT_EMAIL_USER",
    "LOCAL_AGENT_EMAIL_PASSWORD",
    "LOCAL_AGENT_EMAIL_IMAP_HOST",
    "LOCAL_AGENT_EMAIL_IMAP_PORT",
    "LOCAL_AGENT_EMAIL_IMAP_SSL",
    "LOCAL_AGENT_EMAIL_FOLDER",
    "LOCAL_AGENT_EMAIL_MAILDIR",
)


@pytest.fixture(autouse=True)
def _clear_email_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _EMAIL_ENV:
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def sample_workspace(tmp_path: Path) -> Path:
    source = repo_root() / "examples" / "sample_workspace"
    destination = tmp_path / "workspace"
    shutil.copytree(source, destination)
    return destination
