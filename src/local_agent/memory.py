"""Bounded persistent memory with retrieval and summarization."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from local_agent.store import fts5_available, locked_connection
from local_agent.tracing import utc_now

MEMORY_KINDS = ("preference", "decision", "project", "solution", "fact", "summary")
MAX_MEMORIES = 400
RETRIEVE_LIMIT = 6
PREAMBLE_BUDGET = 1800
TOKEN_RE = re.compile(r"[A-Za-z0-9_]{3,}")

REMEMBER_RE = re.compile(
    r"^\s*(?:please\s+)?(?:remember(?:\s+that)?|note that|don't forget(?:\s+that)?)\s+(.+)$",
    re.IGNORECASE | re.DOTALL,
)
PREFER_RE = re.compile(
    r"\b(?:i prefer|i like|always|never|my preference is)\b.{8,240}",
    re.IGNORECASE,
)
DECISION_RE = re.compile(
    r"\b(?:we decided|decision:|going with|let's use|we will use)\b.{8,240}",
    re.IGNORECASE,
)


@dataclass(slots=True)
class MemoryRecord:
    id: str
    kind: str
    content: str
    tags: str
    importance: float
    source: str
    created_at: str
    last_accessed: str
    access_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MemoryStore:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with locked_connection(self.data_dir) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tags TEXT NOT NULL DEFAULT '',
                    importance REAL NOT NULL DEFAULT 0.5,
                    source TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    last_accessed TEXT NOT NULL,
                    access_count INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            self._fts = fts5_available(conn)
            if self._fts:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
                    USING fts5(id UNINDEXED, content, tags)
                    """
                )

    def add(
        self,
        content: str,
        *,
        kind: str = "fact",
        tags: str = "",
        importance: float = 0.6,
        source: str = "",
    ) -> MemoryRecord:
        text = " ".join((content or "").split())
        if not text:
            raise ValueError("Memory content must not be empty.")
        resolved_kind = kind if kind in MEMORY_KINDS else "fact"
        now = utc_now()
        record = MemoryRecord(
            id=uuid.uuid4().hex[:12],
            kind=resolved_kind,
            content=text[:2000],
            tags=tags.strip(),
            importance=max(0.0, min(1.0, float(importance))),
            source=source,
            created_at=now,
            last_accessed=now,
        )
        with locked_connection(self.data_dir) as conn:
            existing = conn.execute(
                "SELECT id FROM memories WHERE lower(content) = lower(?)",
                (record.content,),
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE memories SET last_accessed = ?, importance = MAX(importance, ?) WHERE id = ?",
                    (now, record.importance, existing["id"]),
                )
                row = conn.execute("SELECT * FROM memories WHERE id = ?", (existing["id"],)).fetchone()
                return _row_to_memory(row)
            conn.execute(
                """
                INSERT INTO memories
                (id, kind, content, tags, importance, source, created_at, last_accessed, access_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    record.id,
                    record.kind,
                    record.content,
                    record.tags,
                    record.importance,
                    record.source,
                    record.created_at,
                    record.last_accessed,
                ),
            )
            if getattr(self, "_fts", False):
                conn.execute(
                    "INSERT INTO memories_fts (id, content, tags) VALUES (?, ?, ?)",
                    (record.id, record.content, record.tags),
                )
        self.enforce_bound()
        return record

    def get(self, memory_id: str) -> MemoryRecord | None:
        with locked_connection(self.data_dir) as conn:
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return _row_to_memory(row) if row else None

    def delete(self, memory_id: str) -> bool:
        with locked_connection(self.data_dir) as conn:
            cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            if getattr(self, "_fts", False):
                conn.execute("DELETE FROM memories_fts WHERE id = ?", (memory_id,))
            return cur.rowcount > 0

    def list(self, *, limit: int = 100, kind: str | None = None) -> list[MemoryRecord]:
        sql = "SELECT * FROM memories"
        params: list[Any] = []
        if kind:
            sql += " WHERE kind = ?"
            params.append(kind)
        sql += " ORDER BY last_accessed DESC LIMIT ?"
        params.append(max(1, int(limit)))
        with locked_connection(self.data_dir) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_memory(row) for row in rows]

    def count(self) -> int:
        with locked_connection(self.data_dir) as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM memories").fetchone()
        return int(row["n"] if row else 0)

    def search(self, query: str, *, limit: int = RETRIEVE_LIMIT) -> list[MemoryRecord]:
        text = (query or "").strip()
        cap = max(1, int(limit))
        if not text:
            return self.list(limit=cap)
        tokens = TOKEN_RE.findall(text.lower())
        with locked_connection(self.data_dir) as conn:
            rows: list[Any] = []
            if getattr(self, "_fts", False) and tokens:
                match = " OR ".join(tokens[:12])
                try:
                    rows = conn.execute(
                        """
                        SELECT m.* FROM memories_fts f
                        JOIN memories m ON m.id = f.id
                        WHERE memories_fts MATCH ?
                        ORDER BY m.importance DESC, m.last_accessed DESC
                        LIMIT ?
                        """,
                        (match, cap),
                    ).fetchall()
                except Exception:  # noqa: BLE001 - fall back to LIKE search
                    rows = []
            if not rows:
                clauses = []
                params: list[Any] = []
                for token in tokens[:8] or [text.lower()]:
                    clauses.append("(lower(content) LIKE ? OR lower(tags) LIKE ?)")
                    like = f"%{token}%"
                    params.extend([like, like])
                sql = "SELECT * FROM memories"
                if clauses:
                    sql += " WHERE " + " OR ".join(clauses)
                sql += " ORDER BY importance DESC, last_accessed DESC LIMIT ?"
                params.append(cap)
                rows = conn.execute(sql, params).fetchall()
            now = utc_now()
            ids = [row["id"] for row in rows]
            for memory_id in ids:
                conn.execute(
                    """
                    UPDATE memories
                    SET last_accessed = ?, access_count = access_count + 1
                    WHERE id = ?
                    """,
                    (now, memory_id),
                )
        return [_row_to_memory(row) for row in rows]

    def retrieve_preamble(self, query: str, *, budget: int = PREAMBLE_BUDGET) -> str:
        hits = self.search(query, limit=RETRIEVE_LIMIT)
        if not hits:
            # Still surface a few high-importance preferences for continuity.
            hits = [item for item in self.list(limit=8) if item.kind in {"preference", "decision"}][:3]
        if not hits:
            return ""
        lines = ["Known memory (retrieved, not the full store):"]
        used = len(lines[0])
        for item in hits:
            line = f"- ({item.kind}) {item.content}"
            if used + len(line) + 1 > budget:
                break
            lines.append(line)
            used += len(line) + 1
        return "\n".join(lines) if len(lines) > 1 else ""

    def extract_from_turn(
        self,
        user_text: str,
        assistant_text: str = "",
        *,
        tool_names: list[str] | None = None,
        source: str = "",
    ) -> list[MemoryRecord]:
        written: list[MemoryRecord] = []
        remember = parse_remember_intent(user_text)
        if remember:
            written.append(
                self.add(remember, kind=_infer_kind(remember), importance=0.85, source=source or "intent")
            )
            return written
        prefer = PREFER_RE.search(user_text or "")
        if prefer:
            written.append(
                self.add(prefer.group(0).strip(), kind="preference", importance=0.8, source=source or "heuristic")
            )
        decision = DECISION_RE.search(user_text or "")
        if decision:
            written.append(
                self.add(decision.group(0).strip(), kind="decision", importance=0.75, source=source or "heuristic")
            )
        tools = [name for name in (tool_names or []) if name]
        if tools and (assistant_text or "").strip():
            summary = (
                f"Solved: {(user_text or '').strip()[:180]} "
                f"via {', '.join(tools[:8])}. Outcome: {(assistant_text or '').strip()[:220]}"
            )
            written.append(self.add(summary, kind="solution", tags=" ".join(tools), importance=0.55, source=source or "run"))
        return written

    def enforce_bound(self, *, max_items: int = MAX_MEMORIES) -> None:
        total = self.count()
        if total <= max_items:
            return
        overflow = total - max_items + 20
        with locked_connection(self.data_dir) as conn:
            rows = conn.execute(
                """
                SELECT * FROM memories
                WHERE kind != 'summary'
                ORDER BY importance ASC, last_accessed ASC
                LIMIT ?
                """,
                (max(1, overflow),),
            ).fetchall()
            if not rows:
                return
            snippets = [f"{row['kind']}: {row['content']}" for row in rows]
            ids = [row["id"] for row in rows]
        summary = "Summary of older memories: " + " | ".join(snippets)
        self.add(summary[:2000], kind="summary", importance=0.4, source="compaction")
        for memory_id in ids:
            self.delete(memory_id)

    def export_rows(self) -> list[dict[str, Any]]:
        return [item.to_dict() for item in self.list(limit=10_000)]


def parse_remember_intent(text: str) -> str | None:
    match = REMEMBER_RE.match((text or "").strip())
    if not match:
        return None
    content = match.group(1).strip().strip(".")
    return content or None


def _infer_kind(content: str) -> str:
    lowered = content.lower()
    if any(token in lowered for token in ("prefer", "like", "always", "never")):
        return "preference"
    if any(token in lowered for token in ("decided", "decision", "going with")):
        return "decision"
    if "project" in lowered:
        return "project"
    return "fact"


def _row_to_memory(row: Any) -> MemoryRecord:
    return MemoryRecord(
        id=str(row["id"]),
        kind=str(row["kind"]),
        content=str(row["content"]),
        tags=str(row["tags"] or ""),
        importance=float(row["importance"] or 0.5),
        source=str(row["source"] or ""),
        created_at=str(row["created_at"]),
        last_accessed=str(row["last_accessed"]),
        access_count=int(row["access_count"] or 0),
    )


def memory_stats(store: MemoryStore) -> dict[str, Any]:
    return {"count": store.count(), "kinds": {kind: len(store.list(limit=10_000, kind=kind)) for kind in MEMORY_KINDS}}


# Imported by backup tests that inspect JSON dumps.
def dumps_memory(store: MemoryStore) -> str:
    return json.dumps(store.export_rows(), ensure_ascii=False, indent=2)
