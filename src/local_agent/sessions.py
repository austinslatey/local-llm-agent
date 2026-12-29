"""Per-surface sessions plus a bounded shared transcript."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from local_agent.datadir import ensure_data_layout, session_path, shared_session_path
from local_agent.tracing import utc_now

SHARED_KEEP = 40
SESSION_KEEP = 80


def append_turn(
    data_dir: Path,
    *,
    connector: str,
    chat_id: str,
    role: str,
    content: str,
) -> None:
    root = ensure_data_layout(data_dir)
    record = {
        "ts": utc_now(),
        "connector": connector,
        "chat_id": chat_id,
        "role": role,
        "content": content,
    }
    _append_jsonl(session_path(root, connector, chat_id), record, keep=SESSION_KEEP)
    _append_jsonl(shared_session_path(root), record, keep=SHARED_KEEP)


def load_session(data_dir: Path, connector: str, chat_id: str, *, limit: int = 20) -> list[dict[str, str]]:
    rows = _read_jsonl(session_path(ensure_data_layout(data_dir), connector, chat_id))
    history: list[dict[str, str]] = []
    for row in rows[-limit:]:
        role = str(row.get("role") or "")
        content = str(row.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            history.append({"role": role, "content": content})
    return history


def load_shared(data_dir: Path, *, limit: int = 12) -> list[dict[str, Any]]:
    return _read_jsonl(shared_session_path(ensure_data_layout(data_dir)))[-limit:]


def shared_preamble(data_dir: Path, *, limit: int = 8, budget: int = 900) -> str:
    rows = load_shared(data_dir, limit=limit)
    if not rows:
        return ""
    lines = ["Recent cross-surface turns:"]
    used = len(lines[0])
    for row in rows:
        snippet = " ".join(str(row.get("content") or "").split())
        if len(snippet) > 160:
            snippet = snippet[:157] + "..."
        line = f"- {row.get('connector')}/{row.get('role')}: {snippet}"
        if used + len(line) + 1 > budget:
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines) if len(lines) > 1 else ""


def _append_jsonl(path: Path, record: dict[str, Any], *, keep: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = _read_jsonl(path)
    rows.append(record)
    rows = rows[-keep:]
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            rows.append(payload)
    return rows
