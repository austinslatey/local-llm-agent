"""Isolated subagents with script RPC and inspect/stop/resume."""

from __future__ import annotations

import json
import sys
import threading
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from local_agent.datadir import ensure_data_layout, subagent_dir
from local_agent.sandbox.base import SandboxLimits
from local_agent.sandbox.manager import SandboxManager
from local_agent.store import locked_connection
from local_agent.tracing import utc_now


@dataclass(slots=True)
class SubagentRecord:
    id: str
    task: str
    status: str
    summary: str
    workdir: str
    created_at: str
    updated_at: str
    backend: str = "local"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SubagentManager:
    def __init__(self, data_dir: Path, *, sandbox: SandboxManager | None = None) -> None:
        self.data_dir = ensure_data_layout(data_dir)
        self.sandbox = sandbox or SandboxManager(self.data_dir)
        self._lock = threading.RLock()
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with locked_connection(self.data_dir) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS subagents (
                    id TEXT PRIMARY KEY,
                    task TEXT NOT NULL,
                    status TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    workdir TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    backend TEXT NOT NULL DEFAULT 'local'
                )
                """
            )

    def spawn(self, task: str, *, backend: str = "local") -> SubagentRecord:
        text = (task or "").strip()
        if not text:
            raise ValueError("Subagent task must not be empty.")
        sub_id = uuid.uuid4().hex[:10]
        directory = subagent_dir(self.data_dir, sub_id)
        now = utc_now()
        record = SubagentRecord(
            id=sub_id,
            task=text,
            status="idle",
            summary="Spawned and waiting for work.",
            workdir=str(directory / "work"),
            created_at=now,
            updated_at=now,
            backend=backend or "local",
        )
        self._write_meta(record)
        (directory / "history.jsonl").write_text(
            json.dumps({"ts": now, "role": "user", "content": text}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        with locked_connection(self.data_dir) as conn:
            conn.execute(
                """
                INSERT INTO subagents (id, task, status, summary, workdir, created_at, updated_at, backend)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.task,
                    record.status,
                    record.summary,
                    record.workdir,
                    record.created_at,
                    record.updated_at,
                    record.backend,
                ),
            )
        return record

    def list(self) -> list[SubagentRecord]:
        with locked_connection(self.data_dir) as conn:
            rows = conn.execute("SELECT * FROM subagents ORDER BY created_at DESC").fetchall()
        return [_row_to_record(row) for row in rows]

    def inspect(self, subagent_id: str) -> dict[str, Any]:
        record = self.get(subagent_id)
        if record is None:
            raise KeyError(f"Unknown subagent {subagent_id}")
        directory = subagent_dir(self.data_dir, record.id)
        history = _read_history(directory / "history.jsonl")
        logs = sorted((directory / "logs").glob("*.log"))
        last_log = logs[-1].read_text(encoding="utf-8")[-2000:] if logs else ""
        files = [str(path.relative_to(directory / "work")) for path in (directory / "work").rglob("*") if path.is_file()]
        return {
            "ok": True,
            "subagent": record.to_dict(),
            "history": history[-20:],
            "log_excerpt": last_log,
            "files": files[:50],
        }

    def get(self, subagent_id: str) -> SubagentRecord | None:
        with locked_connection(self.data_dir) as conn:
            row = conn.execute("SELECT * FROM subagents WHERE id = ?", (subagent_id,)).fetchone()
        return _row_to_record(row) if row else None

    def stop(self, subagent_id: str) -> SubagentRecord:
        record = self._require(subagent_id)
        if record.status == "running":
            record.status = "stopped"
            record.summary = "Stopped by request. Resume to continue."
        elif record.status not in {"completed", "failed"}:
            record.status = "stopped"
            record.summary = "Stopped before running."
        record.updated_at = utc_now()
        self._update(record)
        self._append_history(record.id, "system", f"stop:{record.status}")
        return record

    def resume(self, subagent_id: str) -> SubagentRecord:
        record = self._require(subagent_id)
        if record.status == "running":
            return record
        record.status = "idle"
        record.summary = "Resumed. Ready for another script or task."
        record.updated_at = utc_now()
        self._update(record)
        self._append_history(record.id, "system", "resume")
        return record

    def run_script(
        self,
        subagent_id: str,
        script: str,
        *,
        args: list[str] | None = None,
        source: str | None = None,
    ) -> dict[str, Any]:
        record = self._require(subagent_id)
        if record.status == "stopped":
            raise RuntimeError("Subagent is stopped. Resume it before running a script.")
        directory = subagent_dir(self.data_dir, record.id)
        workdir = directory / "work"
        script_name = Path(script).name or "job.py"
        script_path = workdir / script_name
        if source is not None:
            script_path.write_text(source, encoding="utf-8")
        elif not script_path.is_file():
            incoming = Path(script)
            if incoming.is_file():
                script_path.write_text(incoming.read_text(encoding="utf-8"), encoding="utf-8")
            else:
                raise FileNotFoundError(f"Script not found: {script}")
        record.status = "running"
        record.updated_at = utc_now()
        record.summary = f"Running {script_name}"
        self._update(record)
        command = [sys.executable, str(script_path), *(args or [])]
        result = self.sandbox.run(
            command,
            backend=record.backend,
            workdir=workdir,
            limits=SandboxLimits(timeout_seconds=30, network=False),
        )
        log_path = directory / "logs" / f"{utc_now().replace(':', '')}.log"
        log_path.write_text(
            f"$ {' '.join(command)}\n\nSTDOUT\n{result.stdout}\n\nSTDERR\n{result.stderr}\n",
            encoding="utf-8",
        )
        summary = (result.stdout or result.stderr or result.error or "").strip()
        if len(summary) > 400:
            summary = summary[:397] + "..."
        record.status = "completed" if result.ok else "failed"
        record.summary = summary or ("Script finished." if result.ok else "Script failed.")
        record.updated_at = utc_now()
        self._update(record)
        self._append_history(record.id, "assistant", record.summary)
        return {
            "ok": result.ok,
            "id": record.id,
            "status": record.status,
            "summary": record.summary,
            "log_path": str(log_path),
            "backend": result.backend,
            "exit_code": result.exit_code,
        }

    def parent_summary(self, subagent_id: str) -> str:
        record = self._require(subagent_id)
        return f"Subagent {record.id} [{record.status}]: {record.summary}"

    def _require(self, subagent_id: str) -> SubagentRecord:
        record = self.get(subagent_id)
        if record is None:
            raise KeyError(f"Unknown subagent {subagent_id}")
        return record

    def _update(self, record: SubagentRecord) -> None:
        with locked_connection(self.data_dir) as conn:
            conn.execute(
                """
                UPDATE subagents
                SET status = ?, summary = ?, updated_at = ?, backend = ?
                WHERE id = ?
                """,
                (record.status, record.summary, record.updated_at, record.backend, record.id),
            )
        self._write_meta(record)

    def _write_meta(self, record: SubagentRecord) -> None:
        path = subagent_dir(self.data_dir, record.id) / "meta.json"
        path.write_text(json.dumps(record.to_dict(), indent=2) + "\n", encoding="utf-8")

    def _append_history(self, subagent_id: str, role: str, content: str) -> None:
        path = subagent_dir(self.data_dir, subagent_id) / "history.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"ts": utc_now(), "role": role, "content": content}, ensure_ascii=False) + "\n")


def _row_to_record(row: Any) -> SubagentRecord:
    return SubagentRecord(
        id=str(row["id"]),
        task=str(row["task"]),
        status=str(row["status"]),
        summary=str(row["summary"] or ""),
        workdir=str(row["workdir"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
        backend=str(row["backend"] or "local"),
    )


def _read_history(path: Path) -> list[dict[str, Any]]:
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
