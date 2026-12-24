"""Structured JSONL traces for agent runs and eval sessions."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def timestamp_slug() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


class JsonlTracer:
    """Append-only JSONL logger. Each line is one event."""

    def __init__(self, path: Path, *, metadata: dict[str, Any] | None = None) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._closed = False
        header = {"type": "trace_header", "timestamp": utc_now(), **(metadata or {})}
        self._write(header)

    def record(self, event: dict[str, Any]) -> None:
        if self._closed:
            return
        payload = {"timestamp": utc_now(), **event}
        self._write(payload)

    def close(self, final: dict[str, Any]) -> None:
        if self._closed:
            return
        self.record({"type": "final", **final})
        self._closed = True

    def _write(self, payload: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def new_trace_path(traces_dir: Path, *, prefix: str = "run") -> Path:
    traces_dir.mkdir(parents=True, exist_ok=True)
    return traces_dir / f"{prefix}_{timestamp_slug()}.jsonl"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            rows.append(json.loads(text))
    return rows


def latest_files(directory: Path, pattern: str, *, limit: int = 10) -> list[Path]:
    if not directory.is_dir():
        return []
    files = sorted(directory.glob(pattern), key=lambda item: item.stat().st_mtime, reverse=True)
    return files[:limit]


def summarize_trace(path: Path) -> dict[str, Any]:
    events = read_jsonl(path)
    header = next((row for row in events if row.get("type") == "trace_header"), {})
    final = next((row for row in reversed(events) if row.get("type") == "final"), {})
    tools = [row.get("name") for row in events if row.get("type") == "tool"]
    start = next((row for row in events if row.get("type") == "start"), {})
    return {
        "path": str(path),
        "timestamp": header.get("timestamp") or start.get("timestamp"),
        "model": header.get("model") or start.get("model"),
        "prompt_version": header.get("prompt_version") or start.get("prompt_version"),
        "task": start.get("task") or header.get("task"),
        "status": final.get("status"),
        "steps": final.get("steps"),
        "latency_ms": final.get("latency_ms"),
        "tools": tools,
        "output": final.get("output"),
    }
