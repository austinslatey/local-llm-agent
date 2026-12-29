"""Isolated subagents, script RPC, stop, and resume."""

from __future__ import annotations

from pathlib import Path

import pytest

from local_agent.subagents import SubagentManager


def test_subagent_runs_script_and_returns_summary(tmp_path: Path) -> None:
    manager = SubagentManager(tmp_path)
    record = manager.spawn("Compute a checksum")
    result = manager.run_script(
        record.id,
        "job.py",
        source="print('pipeline-ok')\n",
    )
    assert result["ok"] is True
    assert "pipeline-ok" in result["summary"]
    inspected = manager.inspect(record.id)
    assert inspected["subagent"]["status"] == "completed"
    assert "pipeline-ok" in inspected["log_excerpt"]
    parent = manager.parent_summary(record.id)
    assert record.id in parent
    assert "pipeline-ok" in parent


def test_stop_blocks_script_until_resume(tmp_path: Path) -> None:
    manager = SubagentManager(tmp_path)
    record = manager.spawn("Wait")
    stopped = manager.stop(record.id)
    assert stopped.status == "stopped"
    with pytest.raises(RuntimeError, match="stopped"):
        manager.run_script(record.id, "job.py", source="print(1)\n")
    resumed = manager.resume(record.id)
    assert resumed.status == "idle"
    result = manager.run_script(record.id, "job.py", source="print('resumed')\n")
    assert result["ok"] is True
    assert "resumed" in result["summary"]
