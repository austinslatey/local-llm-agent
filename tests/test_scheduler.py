"""Natural-language schedules, due jobs, and low-noise notifications."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from local_agent.scheduler import Scheduler, parse_schedule, parse_schedule_intent, should_notify


def test_parse_plain_language_schedules() -> None:
    now = datetime(2026, 12, 29, 7, 0, tzinfo=UTC)
    morning = parse_schedule("every morning at 8 write a daily brief", now=now)
    assert morning.kind == "daily"
    assert morning.hour == 8
    assert "brief" in morning.prompt

    delay = parse_schedule("in 10 minutes check the backup", now=now)
    assert delay.kind == "once"
    assert delay.next_run == now + timedelta(minutes=10)

    interval = parse_schedule("every 30 minutes monitor disk", now=now)
    assert interval.kind == "interval"
    assert interval.interval_seconds == 1800


def test_schedule_intent_detection() -> None:
    assert parse_schedule_intent("Schedule a daily brief every morning at 8")
    assert parse_schedule_intent("list my tasks") is None


def test_due_job_fires_and_quiet_results_do_not_notify(tmp_path: Path) -> None:
    scheduler = Scheduler(tmp_path, runner=lambda _prompt: "nothing to report")
    now = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
    due = scheduler.add(parse_schedule("in 5 minutes Write a daily brief", now=now - timedelta(minutes=6)))
    events = scheduler.tick(now=now)
    assert events
    assert events[0]["job_id"] == due.id
    assert events[0]["notify"] is False
    assert should_notify("error", "boom") is True
    assert should_notify("completed", "Backup finished with 3 new files") is True


def test_failed_job_notifies(tmp_path: Path) -> None:
    def boom(_prompt: str) -> str:
        raise RuntimeError("disk full")

    scheduler = Scheduler(tmp_path, runner=boom)
    now = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
    scheduler.add(parse_schedule("in 1 minutes backup notes", now=now - timedelta(minutes=2)))
    events = scheduler.tick(now=now)
    assert events[0]["status"] == "error"
    assert events[0]["notify"] is True
    notes = scheduler.notifications()
    assert notes
