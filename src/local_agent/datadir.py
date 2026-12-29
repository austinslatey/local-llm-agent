"""Persistent agent data directory layout."""

from __future__ import annotations

import os
from pathlib import Path

from local_agent.config import user_data_dir

DATA_SUBDIRS = (
    "skills",
    "sessions",
    "scheduler",
    "subagents",
    "sandbox",
    "sandbox/work",
    "backups",
)


def resolve_data_dir(path: str | Path | None = None) -> Path:
    """Return the writable agent data directory, creating it if needed."""
    if path is not None:
        target = Path(path).expanduser()
        target.mkdir(parents=True, exist_ok=True)
        return target.resolve()
    override = (os.environ.get("LOCAL_AGENT_DATA_DIR") or "").strip()
    if override:
        target = Path(override).expanduser()
        target.mkdir(parents=True, exist_ok=True)
        return target.resolve()
    return user_data_dir()


def ensure_data_layout(root: Path | None = None) -> Path:
    """Create the identity/memory/skills/session directories."""
    data_dir = resolve_data_dir(root)
    for relative in DATA_SUBDIRS:
        (data_dir / relative).mkdir(parents=True, exist_ok=True)
    (data_dir / "sessions" / "shared.jsonl").touch(exist_ok=True)
    return data_dir


def db_path(root: Path) -> Path:
    return root / "agent.db"


def identity_path(root: Path) -> Path:
    return root / "identity.json"


def skills_dir(root: Path) -> Path:
    return root / "skills"


def sessions_dir(root: Path) -> Path:
    return root / "sessions"


def shared_session_path(root: Path) -> Path:
    return sessions_dir(root) / "shared.jsonl"


def session_path(root: Path, connector: str, chat_id: str) -> Path:
    safe_connector = _safe_segment(connector)
    safe_chat = _safe_segment(chat_id)
    path = sessions_dir(root) / safe_connector / f"{safe_chat}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def notifications_path(root: Path) -> Path:
    path = root / "scheduler" / "notifications.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def subagent_dir(root: Path, subagent_id: str) -> Path:
    path = root / "subagents" / _safe_segment(subagent_id)
    path.mkdir(parents=True, exist_ok=True)
    (path / "work").mkdir(exist_ok=True)
    (path / "logs").mkdir(exist_ok=True)
    return path


def sandbox_work_dir(root: Path, run_id: str) -> Path:
    path = root / "sandbox" / "work" / _safe_segment(run_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def backups_dir(root: Path) -> Path:
    path = root / "backups"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _safe_segment(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in str(value))
    cleaned = cleaned.strip("._") or "default"
    return cleaned[:80]
