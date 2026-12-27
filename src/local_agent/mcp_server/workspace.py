"""Sandboxed workspace operations for notes, files, and tasks."""

from __future__ import annotations

import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

TEXT_SUFFIXES = {".md", ".txt", ".json", ".csv", ".yml", ".yaml"}
MAX_READ_BYTES = 200_000
MAX_WRITE_BYTES = 200_000
TASKS_FILE = "tasks.json"
TASKS_MD = "TASKS.md"


class WorkspaceError(ValueError):
    """Raised when a workspace operation is invalid or unsafe."""


def default_workspace() -> Path:
    raw = os.getenv("LOCAL_AGENT_WORKSPACE")
    if not raw:
        raw = "examples/sample_workspace"
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def ensure_workspace(root: Path) -> Path:
    resolved = root.expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    (resolved / "inbox").mkdir(exist_ok=True)
    (resolved / "notes").mkdir(exist_ok=True)
    tasks_path = resolved / TASKS_FILE
    if not tasks_path.exists():
        _write_tasks(resolved, {"tasks": []})
    return resolved


def resolve_in_workspace(root: Path, user_path: str, *, must_exist: bool = False) -> Path:
    """Resolve a user path and reject anything that escapes the workspace root."""
    relative = "." if user_path is None or str(user_path).strip() == "" else str(user_path).strip()
    relative = relative.replace("\\", "/")

    if "\x00" in relative:
        raise WorkspaceError("Path contains a NUL byte.")

    root_resolved = root.resolve()
    raw = Path(relative)
    candidate = raw if raw.is_absolute() else (root_resolved / raw)
    try:
        resolved = candidate.resolve()
    except OSError as exc:
        raise WorkspaceError(f"Could not resolve path {user_path!r}: {exc}") from exc

    if not _is_relative_to(resolved, root_resolved):
        raise WorkspaceError(
            f"Path {user_path!r} is outside the workspace sandbox ({root_resolved})."
        )
    if must_exist and not resolved.exists():
        raise WorkspaceError(f"File not found: {user_path}")
    return resolved


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _rel(root: Path, path: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def list_files(root: Path, directory: str = ".", pattern: str = "*") -> dict[str, Any]:
    target = resolve_in_workspace(root, directory, must_exist=True)
    if not target.is_dir():
        raise WorkspaceError(f"{directory!r} is not a directory.")
    if ".." in Path(pattern).parts:
        raise WorkspaceError("Glob pattern cannot contain '..'.")
    matches: list[dict[str, Any]] = []
    for path in sorted(target.glob(pattern)):
        resolved = path.resolve()
        if not _is_relative_to(resolved, root.resolve()):
            continue
        matches.append(
            {
                "path": _rel(root, resolved),
                "type": "dir" if resolved.is_dir() else "file",
                "bytes": resolved.stat().st_size if resolved.is_file() else None,
            }
        )
    return {"ok": True, "directory": _rel(root, target) if target != root.resolve() else ".", "files": matches}


def search_notes(root: Path, query: str, *, max_hits: int = 25) -> dict[str, Any]:
    if not query or not query.strip():
        raise WorkspaceError("Search query must not be empty.")
    needle = query.strip().lower()
    hits: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        resolved = path.resolve()
        if not _is_relative_to(resolved, root.resolve()):
            continue
        try:
            text = resolved.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if needle not in text.lower() and needle not in path.name.lower():
            continue
        snippet = _snippet(text, needle)
        hits.append({"path": _rel(root, resolved), "snippet": snippet})
        if len(hits) >= max_hits:
            break
    return {"ok": True, "query": query, "hits": hits, "count": len(hits)}


def _snippet(text: str, needle: str, radius: int = 80) -> str:
    lower = text.lower()
    index = lower.find(needle)
    if index < 0:
        compact = " ".join(text.split())
        return compact[: radius * 2]
    start = max(0, index - radius)
    end = min(len(text), index + len(needle) + radius)
    snippet = text[start:end].replace("\n", " ")
    prefix = "..." if start else ""
    suffix = "..." if end < len(text) else ""
    return f"{prefix}{snippet}{suffix}"


def read_file(root: Path, path: str) -> dict[str, Any]:
    target = resolve_in_workspace(root, path, must_exist=True)
    if not target.is_file():
        raise WorkspaceError(f"{path!r} is not a file.")
    size = target.stat().st_size
    if size > MAX_READ_BYTES:
        raise WorkspaceError(f"{path!r} is larger than the {MAX_READ_BYTES} byte read limit.")
    try:
        content = target.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise WorkspaceError(f"{path!r} is not valid UTF-8 text.") from exc
    return {"ok": True, "path": _rel(root, target), "bytes": size, "content": content}


def write_note(root: Path, path: str, content: str, *, overwrite: bool = True) -> dict[str, Any]:
    if content is None:
        raise WorkspaceError("Note content is required.")
    encoded = content.encode("utf-8")
    if len(encoded) > MAX_WRITE_BYTES:
        raise WorkspaceError(f"Note exceeds the {MAX_WRITE_BYTES} byte write limit.")
    target = resolve_in_workspace(root, path)
    if target.exists() and target.is_dir():
        raise WorkspaceError(f"{path!r} is a directory.")
    if target.exists() and not overwrite:
        raise WorkspaceError(f"{path!r} already exists and overwrite is false.")
    if target.suffix.lower() not in {".md", ".txt"}:
        raise WorkspaceError("Notes must use a .md or .txt extension.")
    target.parent.mkdir(parents=True, exist_ok=True)
    # Re-check after mkdir in case of symlink races.
    resolve_in_workspace(root, str(target))
    target.write_text(content, encoding="utf-8")
    return {
        "ok": True,
        "path": _rel(root, target),
        "bytes": len(encoded),
        "created": True,
    }


def _tasks_path(root: Path) -> Path:
    return resolve_in_workspace(root, TASKS_FILE)


def load_tasks(root: Path) -> dict[str, Any]:
    path = _tasks_path(root)
    if not path.exists():
        return {"tasks": []}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise WorkspaceError(f"tasks.json is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("tasks"), list):
        raise WorkspaceError("tasks.json must be an object with a 'tasks' array.")
    return payload


def _write_tasks(root: Path, payload: dict[str, Any]) -> None:
    path = root / TASKS_FILE
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (root / TASKS_MD).write_text(_render_tasks_markdown(payload), encoding="utf-8")


def _render_tasks_markdown(payload: dict[str, Any]) -> str:
    lines = ["# Tasks", ""]
    tasks = payload.get("tasks") or []
    if not tasks:
        lines.append("_No tasks yet._")
        lines.append("")
        return "\n".join(lines)
    for task in tasks:
        status = "x" if task.get("status") == "done" else " "
        due = f" (due {task['due']})" if task.get("due") else ""
        tags = f" [{', '.join(task.get('tags') or [])}]" if task.get("tags") else ""
        lines.append(
            f"- [{status}] `{task.get('id')}` **{task.get('priority', 'medium')}** "
            f"{task.get('title')}{due}{tags}"
        )
    lines.append("")
    return "\n".join(lines)


def _next_task_id(tasks: list[dict[str, Any]]) -> str:
    highest = 0
    for task in tasks:
        match = re.fullmatch(r"t(\d+)", str(task.get("id", "")))
        if match:
            highest = max(highest, int(match.group(1)))
    return f"t{highest + 1}"


def list_tasks(root: Path, status: str | None = None, tag: str | None = None) -> dict[str, Any]:
    payload = load_tasks(root)
    tasks = list(payload.get("tasks") or [])
    if status:
        wanted = status.strip().lower()
        tasks = [task for task in tasks if str(task.get("status", "")).lower() == wanted]
    if tag:
        needle = tag.strip().lower()
        tasks = [
            task
            for task in tasks
            if needle in [str(item).lower() for item in (task.get("tags") or [])]
        ]
    return {"ok": True, "count": len(tasks), "tasks": tasks}


def add_task(
    root: Path,
    title: str,
    *,
    priority: str = "medium",
    tags: list[str] | None = None,
    due: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    if not title or not title.strip():
        raise WorkspaceError("Task title is required.")
    normalized_priority = (priority or "medium").strip().lower()
    if normalized_priority not in {"low", "medium", "high"}:
        raise WorkspaceError("Priority must be one of: low, medium, high.")
    payload = load_tasks(root)
    tasks = list(payload.get("tasks") or [])
    task = {
        "id": _next_task_id(tasks),
        "title": title.strip(),
        "status": "open",
        "priority": normalized_priority,
        "tags": [str(tag).strip() for tag in (tags or []) if str(tag).strip()],
        "due": due.strip() if isinstance(due, str) and due.strip() else None,
        "notes": notes.strip() if isinstance(notes, str) and notes.strip() else "",
        "created_at": datetime.now(UTC).isoformat(),
        "completed_at": None,
    }
    tasks.append(task)
    payload["tasks"] = tasks
    _write_tasks(root, payload)
    return {"ok": True, "task": task}


def complete_task(root: Path, task_id: str) -> dict[str, Any]:
    if not task_id or not str(task_id).strip():
        raise WorkspaceError("task_id is required.")
    payload = load_tasks(root)
    wanted = str(task_id).strip()
    for task in payload.get("tasks") or []:
        if str(task.get("id")) == wanted or str(task.get("title", "")).lower() == wanted.lower():
            if task.get("status") == "done":
                return {"ok": True, "task": task, "already_done": True}
            task["status"] = "done"
            task["completed_at"] = datetime.now(UTC).isoformat()
            _write_tasks(root, payload)
            return {"ok": True, "task": task, "already_done": False}
    raise WorkspaceError(f"No task found matching {task_id!r}.")


def triage_inbox(root: Path) -> dict[str, Any]:
    inbox = resolve_in_workspace(root, "inbox")
    if not inbox.exists():
        return {"ok": True, "count": 0, "items": [], "message": "Inbox directory is missing."}
    items: list[dict[str, Any]] = []
    for path in sorted(inbox.glob("*")):
        if not path.is_file() or path.suffix.lower() not in {".md", ".txt"}:
            continue
        resolved = path.resolve()
        if not _is_relative_to(resolved, root.resolve()):
            continue
        text = resolved.read_text(encoding="utf-8")
        items.append(
            {
                "path": _rel(root, resolved),
                "title": _first_heading(text) or path.stem,
                "preview": " ".join(text.split())[:280],
                "content": text,
            }
        )
    message = "Inbox is empty." if not items else f"{len(items)} inbox item(s) ready for triage."
    return {"ok": True, "count": len(items), "items": items, "message": message}


def _first_heading(text: str) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip()
    return None
