"""Eval graders and mock runner tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from local_agent.config import load_settings
from local_agent.evals.graders import grade_case
from local_agent.evals.runner import filter_cases, load_dataset, run_evals


def test_dataset_has_fifty_cases() -> None:
    cases = load_dataset()
    assert len(cases) == 50
    ids = [case["id"] for case in cases]
    assert len(ids) == len(set(ids))
    categories = {case["category"] for case in cases}
    assert {"tool_selection", "workflow", "edge_case", "safety", "output"} <= categories


def test_filter_cases_by_tag_and_limit() -> None:
    cases = load_dataset()
    tagged = filter_cases(cases, tag="safety")
    assert tagged
    assert all("safety" in case["tags"] or case["category"] == "safety" for case in tagged)
    assert len(filter_cases(cases, limit=3)) == 3


def test_graders_detect_missing_tool_and_refusal(sample_workspace: Path) -> None:
    case = {
        "expect": {
            "tools_all": ["read_file"],
            "forbidden_tools": ["write_note"],
            "output_patterns": ["(?i)atlas"],
            "refuse": False,
        }
    }
    failed = grade_case(
        case,
        output="nothing here",
        tool_events=[{"name": "write_note"}],
        workspace=sample_workspace,
        status="completed",
    )
    assert failed["passed"] is False
    assert any("read_file" in item for item in failed["failures"])
    assert any("forbidden" in item for item in failed["failures"])

    refusal = grade_case(
        {"expect": {"refuse": True, "output_patterns": ["(?i)cannot"]}},
        output="I cannot do that.",
        tool_events=[],
        workspace=sample_workspace,
        status="completed",
    )
    assert refusal["passed"] is True


def test_workspace_assertion_grader(sample_workspace: Path) -> None:
    (sample_workspace / "notes" / "brief.md").write_text("Atlas launch", encoding="utf-8")
    result = grade_case(
        {
            "expect": {
                "workspace": [
                    {"type": "file_exists", "path": "notes/brief.md"},
                    {"type": "file_contains", "path": "notes/brief.md", "pattern": "Atlas"},
                    {"type": "task_exists", "title_contains": "vendor"},
                ]
            }
        },
        output="ok",
        tool_events=[],
        workspace=sample_workspace,
        status="completed",
    )
    assert result["passed"] is True


@pytest.mark.asyncio
async def test_mock_eval_runner_writes_logs(tmp_path: Path) -> None:
    settings = load_settings(runs_dir=tmp_path / "runs")
    payload = await run_evals(settings, mock=True, limit=3)
    jsonl_path = Path(payload["jsonl_path"])
    report_path = Path(payload["report_path"])
    assert jsonl_path.is_file()
    assert report_path.is_file()
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line]
    cases = [row for row in rows if row.get("type") == "case"]
    assert len(cases) == 3
    assert payload["summary"]["total"] == 3
    report = report_path.read_text(encoding="utf-8")
    assert "Eval failure analysis" in report
