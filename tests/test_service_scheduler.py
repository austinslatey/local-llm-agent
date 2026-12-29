"""Gateway service files and scheduler retry/catch-up."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from local_agent.scheduler import Scheduler, parse_schedule
from local_agent.service import install_service, service_status, uninstall_service


def test_failed_job_retries_with_backoff(tmp_path: Path) -> None:
    calls = {"n": 0}

    def boom(_prompt: str) -> str:
        calls["n"] += 1
        raise RuntimeError("temporary")

    scheduler = Scheduler(tmp_path, runner=boom)
    now = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
    scheduler.add(parse_schedule("in 1 minutes backup notes", now=now - timedelta(minutes=2)))
    first = scheduler.tick(now=now)
    assert first[0]["status"] == "error"
    assert first[0]["retry_count"] == 1
    job = scheduler.list()[0]
    assert job.enabled is True
    later = scheduler.tick(now=now + timedelta(seconds=31))
    assert later
    assert calls["n"] == 2


def test_overdue_job_marks_catch_up(tmp_path: Path) -> None:
    scheduler = Scheduler(tmp_path, runner=lambda prompt: f"ran {prompt}")
    now = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
    scheduler.add(parse_schedule("in 5 minutes write a daily brief", now=now - timedelta(hours=3)))
    events = scheduler.tick(now=now)
    assert events[0]["catch_up"] is True
    assert events[0]["status"] == "completed"


def test_service_install_writes_unit(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("local_agent.service._kind", lambda: "linux")
    monkeypatch.setattr("local_agent.service.Path.home", lambda: tmp_path)
    monkeypatch.setattr(
        "local_agent.service._run",
        lambda command, check=False: __import__("subprocess").CompletedProcess(command, 0, "", ""),
    )
    payload = install_service()
    assert payload["installed"] is True
    unit = tmp_path / ".config" / "systemd" / "user" / "local-agent-gateway.service"
    assert unit.is_file()
    assert "gateway" in unit.read_text(encoding="utf-8")
    status = service_status()
    assert status["platform"] == "linux"
    uninstall_service()
    assert not unit.is_file()
