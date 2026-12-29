"""Natural-language scheduler with low-noise notifications."""

from __future__ import annotations

import json
import re
import threading
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from local_agent.datadir import notifications_path
from local_agent.store import locked_connection
from local_agent.tracing import utc_now

JobRunner = Callable[[str], str]
Notifier = Callable[[dict[str, Any]], None]

QUIET_PATTERNS = (
    "nothing to report",
    "no changes",
    "no change",
    "nothing new",
    "all quiet",
    "no updates",
)

SCHEDULE_HINT_RE = re.compile(
    r"\b(schedule|every|daily|hourly|weekly|tomorrow|tonight|in \d+|at \d{1,2}(:\d{2})?\s*(am|pm)?)\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class Job:
    id: str
    prompt: str
    schedule_text: str
    kind: str
    next_run: str
    interval_seconds: int | None = None
    hour: int | None = None
    minute: int | None = None
    weekday: int | None = None
    enabled: bool = True
    last_run: str | None = None
    last_status: str | None = None
    last_output: str | None = None
    created_at: str = ""
    retry_count: int = 0
    catch_up: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ParsedSchedule:
    kind: str
    next_run: datetime
    interval_seconds: int | None = None
    hour: int | None = None
    minute: int | None = None
    weekday: int | None = None
    prompt: str = ""
    schedule_text: str = ""


class Scheduler:
    def __init__(
        self,
        data_dir: Path,
        *,
        runner: JobRunner | None = None,
        notifier: Notifier | None = None,
        tick_seconds: float = 5.0,
    ) -> None:
        self.data_dir = data_dir
        self.runner = runner
        self.notifier = notifier
        self.tick_seconds = tick_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with locked_connection(self.data_dir) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    prompt TEXT NOT NULL,
                    schedule_text TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    next_run TEXT NOT NULL,
                    interval_seconds INTEGER,
                    hour INTEGER,
                    minute INTEGER,
                    weekday INTEGER,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    last_run TEXT,
                    last_status TEXT,
                    last_output TEXT,
                    created_at TEXT NOT NULL,
                    retry_count INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            columns = {row[1] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()}
            if "retry_count" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN retry_count INTEGER NOT NULL DEFAULT 0")

    def add_from_text(self, text: str, *, now: datetime | None = None) -> Job:
        parsed = parse_schedule(text, now=now)
        return self.add(parsed)

    def add(self, parsed: ParsedSchedule) -> Job:
        job = Job(
            id=uuid.uuid4().hex[:10],
            prompt=parsed.prompt,
            schedule_text=parsed.schedule_text,
            kind=parsed.kind,
            next_run=parsed.next_run.astimezone(UTC).isoformat(),
            interval_seconds=parsed.interval_seconds,
            hour=parsed.hour,
            minute=parsed.minute,
            weekday=parsed.weekday,
            enabled=True,
            created_at=utc_now(),
        )
        with locked_connection(self.data_dir) as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    id, prompt, schedule_text, kind, next_run, interval_seconds,
                    hour, minute, weekday, enabled, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    job.id,
                    job.prompt,
                    job.schedule_text,
                    job.kind,
                    job.next_run,
                    job.interval_seconds,
                    job.hour,
                    job.minute,
                    job.weekday,
                    job.created_at,
                ),
            )
        return job

    def list(self) -> list[Job]:
        with locked_connection(self.data_dir) as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY next_run ASC").fetchall()
        return [_row_to_job(row) for row in rows]

    def get(self, job_id: str) -> Job | None:
        with locked_connection(self.data_dir) as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return _row_to_job(row) if row else None

    def delete(self, job_id: str) -> bool:
        with locked_connection(self.data_dir) as conn:
            cur = conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            return cur.rowcount > 0

    def due(self, *, now: datetime | None = None) -> list[Job]:
        current = (now or datetime.now(UTC)).astimezone(UTC).isoformat()
        with locked_connection(self.data_dir) as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE enabled = 1 AND next_run <= ? ORDER BY next_run ASC",
                (current,),
            ).fetchall()
        return [_row_to_job(row) for row in rows]

    def run_job(self, job: Job, *, now: datetime | None = None) -> dict[str, Any]:
        current = now or datetime.now(UTC)
        status = "completed"
        output = ""
        try:
            if self.runner is None:
                raise RuntimeError("No job runner is configured.")
            output = str(self.runner(job.prompt) or "")
        except Exception as exc:  # noqa: BLE001 - job failures must be recorded
            status = "error"
            output = str(exc)
        overdue = False
        try:
            scheduled = datetime.fromisoformat(job.next_run)
            if scheduled.tzinfo is None:
                scheduled = scheduled.replace(tzinfo=UTC)
            overdue = scheduled < current - timedelta(seconds=30)
        except ValueError:
            overdue = False
        retry_count = int(job.retry_count or 0)
        if status == "error" and retry_count < 3:
            delay = 30 * (2**retry_count)
            next_run = current + timedelta(seconds=delay)
            enabled = True
            retry_count += 1
        else:
            next_run = _advance(job, current)
            enabled = job.kind != "once"
            retry_count = 0 if status == "completed" else retry_count
        with locked_connection(self.data_dir) as conn:
            conn.execute(
                """
                UPDATE jobs
                SET last_run = ?, last_status = ?, last_output = ?, next_run = ?, enabled = ?, retry_count = ?
                WHERE id = ?
                """,
                (
                    current.astimezone(UTC).isoformat(),
                    status,
                    output[:4000],
                    next_run.isoformat() if next_run else job.next_run,
                    1 if enabled and next_run else 0,
                    retry_count,
                    job.id,
                ),
            )
        event = {
            "ts": utc_now(),
            "job_id": job.id,
            "status": status,
            "prompt": job.prompt,
            "output": output[:1000],
            "notify": should_notify(status, output),
            "catch_up": overdue,
            "retry_count": retry_count,
        }
        _append_notification(self.data_dir, event)
        if event["notify"] and self.notifier is not None:
            self.notifier(event)
        return event

    def tick(self, *, now: datetime | None = None) -> list[dict[str, Any]]:
        results = []
        for job in self.due(now=now):
            results.append(self.run_job(job, now=now))
        return results

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="local-agent-scheduler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=2.0)
        self._thread = None

    def notifications(self, *, limit: int = 50) -> list[dict[str, Any]]:
        path = notifications_path(self.data_dir)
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
        return rows[-limit:]

    def _loop(self) -> None:
        while not self._stop.wait(self.tick_seconds):
            try:
                self.tick()
            except Exception:  # noqa: BLE001 - keep the ticker alive
                continue


def parse_schedule(text: str, *, now: datetime | None = None) -> ParsedSchedule:
    raw = " ".join((text or "").split())
    if not raw:
        raise ValueError("Describe the schedule in plain language, for example 'every morning at 8'.")
    current = (now or datetime.now(UTC)).astimezone(UTC)
    prompt = _extract_prompt(raw)
    lowered = raw.lower()

    delay = re.search(r"\bin\s+(\d+)\s+(minute|minutes|hour|hours|day|days)\b", lowered)
    if delay:
        amount = int(delay.group(1))
        unit = delay.group(2)
        delta = {
            "minute": timedelta(minutes=amount),
            "minutes": timedelta(minutes=amount),
            "hour": timedelta(hours=amount),
            "hours": timedelta(hours=amount),
            "day": timedelta(days=amount),
            "days": timedelta(days=amount),
        }[unit]
        return ParsedSchedule(
            kind="once",
            next_run=current + delta,
            prompt=prompt,
            schedule_text=raw,
        )

    every_n = re.search(r"\bevery\s+(\d+)\s+(minute|minutes|hour|hours|day|days)\b", lowered)
    if every_n:
        amount = int(every_n.group(1))
        unit = every_n.group(2)
        seconds = {
            "minute": 60,
            "minutes": 60,
            "hour": 3600,
            "hours": 3600,
            "day": 86400,
            "days": 86400,
        }[unit] * amount
        return ParsedSchedule(
            kind="interval",
            next_run=current + timedelta(seconds=seconds),
            interval_seconds=seconds,
            prompt=prompt,
            schedule_text=raw,
        )

    if re.search(r"\bhourly\b|\bevery hour\b", lowered):
        return ParsedSchedule(
            kind="interval",
            next_run=current + timedelta(hours=1),
            interval_seconds=3600,
            prompt=prompt,
            schedule_text=raw,
        )

    weekday = _parse_weekday(lowered)
    hour, minute = _parse_clock(lowered)
    if weekday is not None:
        nxt = _next_weekday(current, weekday, hour if hour is not None else 9, minute or 0)
        return ParsedSchedule(
            kind="weekly",
            next_run=nxt,
            hour=hour if hour is not None else 9,
            minute=minute or 0,
            weekday=weekday,
            prompt=prompt,
            schedule_text=raw,
        )

    daily = bool(re.search(r"\b(every day|daily|every morning|every evening|each morning)\b", lowered))
    if daily or hour is not None:
        if hour is None:
            hour, minute = (8, 0) if "morning" in lowered else (18, 0) if "evening" in lowered else (9, 0)
        nxt = _next_clock(current, hour, minute or 0)
        kind = "daily" if daily or "tomorrow" not in lowered else "once"
        if "tomorrow" in lowered and not daily:
            kind = "once"
            nxt = _next_clock(current, hour, minute or 0)
        return ParsedSchedule(
            kind=kind if daily else ("daily" if hour is not None and "tomorrow" not in lowered else kind),
            next_run=nxt,
            hour=hour,
            minute=minute or 0,
            prompt=prompt,
            schedule_text=raw,
        )

    raise ValueError(
        "Could not understand that schedule. Try 'every morning at 8', "
        "'every 30 minutes', 'in 10 minutes', or 'every Monday at 9'."
    )


def looks_like_schedule(text: str) -> bool:
    return bool(SCHEDULE_HINT_RE.search(text or "")) and (
        "schedule" in (text or "").lower()
        or bool(re.search(r"\b(every|daily|hourly|weekly|in \d+\s+(minute|hour|day))", (text or "").lower()))
    )


def should_notify(status: str, output: str) -> bool:
    if status != "completed":
        return True
    text = " ".join((output or "").lower().split())
    if not text:
        return False
    return not any(pattern in text for pattern in QUIET_PATTERNS)


def parse_schedule_intent(text: str) -> str | None:
    raw = (text or "").strip()
    if not raw:
        return None
    if raw.lower().startswith("schedule "):
        return raw
    if looks_like_schedule(raw) and re.search(r"\b(run|remind|brief|backup|report|monitor|check)\b", raw.lower()):
        return raw
    return None


def _extract_prompt(text: str) -> str:
    cleaned = re.sub(r"^\s*schedule\s+", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"\b(every\s+\d+\s+(minutes?|hours?|days?)|every morning(?: at \d{1,2}(?::\d{2})?\s*(?:am|pm)?)?|"
        r"every evening(?: at \d{1,2}(?::\d{2})?\s*(?:am|pm)?)?|every day(?: at \d{1,2}(?::\d{2})?\s*(?:am|pm)?)?|"
        r"hourly|every hour|"
        r"every (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)(?: at \d{1,2}(?::\d{2})?\s*(?:am|pm)?)?|"
        r"in \d+\s+(?:minutes?|hours?|days?)|tomorrow(?: at \d{1,2}(?::\d{2})?\s*(?:am|pm)?)?|"
        r"at \d{1,2}(?::\d{2})?\s*(?:am|pm)?)\b",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\b(to|please|a|the)\b", " ", cleaned, flags=re.IGNORECASE)
    prompt = " ".join(cleaned.split()).strip(" .")
    return prompt or text


def _parse_clock(text: str) -> tuple[int | None, int | None]:
    match = re.search(r"\b(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", text)
    if not match:
        if "morning" in text:
            return 8, 0
        if "evening" in text or "tonight" in text:
            return 18, 0
        return None, None
    hour = int(match.group(1))
    minute = int(match.group(2) or 0)
    meridiem = match.group(3)
    if meridiem == "pm" and hour < 12:
        hour += 12
    if meridiem == "am" and hour == 12:
        hour = 0
    if hour > 23 or minute > 59:
        return None, None
    # Bare numbers that are part of "every 30 minutes" should not count as a clock.
    if (
        "every" in text
        and "minute" in text
        and match.group(0).strip() in text
        and re.search(r"every\s+\d+\s+minutes?", text)
        and " at " not in text
    ):
        return None, None
    return hour, minute


def _parse_weekday(text: str) -> int | None:
    names = {
        "monday": 0,
        "tuesday": 1,
        "wednesday": 2,
        "thursday": 3,
        "friday": 4,
        "saturday": 5,
        "sunday": 6,
    }
    for name, index in names.items():
        if re.search(rf"\b{name}\b", text):
            return index
    return None


def _next_clock(now: datetime, hour: int, minute: int) -> datetime:
    candidate = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if candidate <= now:
        candidate += timedelta(days=1)
    return candidate


def _next_weekday(now: datetime, weekday: int, hour: int, minute: int) -> datetime:
    candidate = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    days = (weekday - candidate.weekday()) % 7
    candidate = candidate + timedelta(days=days)
    if candidate <= now:
        candidate += timedelta(days=7)
    return candidate


def _advance(job: Job, now: datetime) -> datetime | None:
    current = now.astimezone(UTC)
    if job.kind == "once":
        return None
    if job.kind == "interval" and job.interval_seconds:
        return current + timedelta(seconds=int(job.interval_seconds))
    if job.kind == "daily":
        return _next_clock(current, int(job.hour or 9), int(job.minute or 0))
    if job.kind == "weekly":
        return _next_weekday(current, int(job.weekday or 0), int(job.hour or 9), int(job.minute or 0))
    return current + timedelta(days=1)


def _row_to_job(row: Any) -> Job:
    return Job(
        id=str(row["id"]),
        prompt=str(row["prompt"]),
        schedule_text=str(row["schedule_text"]),
        kind=str(row["kind"]),
        next_run=str(row["next_run"]),
        interval_seconds=row["interval_seconds"],
        hour=row["hour"],
        minute=row["minute"],
        weekday=row["weekday"],
        enabled=bool(row["enabled"]),
        last_run=row["last_run"],
        last_status=row["last_status"],
        last_output=row["last_output"],
        created_at=str(row["created_at"]),
        retry_count=int(row["retry_count"] or 0) if "retry_count" in row else 0,
    )


def _append_notification(data_dir: Path, event: dict[str, Any]) -> None:
    path = notifications_path(data_dir)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")
