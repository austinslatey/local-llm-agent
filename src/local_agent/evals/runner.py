"""Run the eval dataset, grade each case, and write JSONL plus a Markdown report."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from local_agent.agent import Agent
from local_agent.config import Settings, bundled_dataset_path, bundled_sample_workspace
from local_agent.evals.graders import grade_case, llm_judge
from local_agent.llm import ChatModel, LocalLLM
from local_agent.mcp_client import MCPClientManager
from local_agent.mock_llm import MockLLM
from local_agent.tracing import JsonlTracer, read_jsonl, timestamp_slug, utc_now


def load_dataset(path: Path | None = None) -> list[dict[str, Any]]:
    dataset = path or bundled_dataset_path()
    cases: list[dict[str, Any]] = []
    with dataset.open(encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                cases.append(json.loads(text))
    return cases


def filter_cases(
    cases: list[dict[str, Any]],
    *,
    tag: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    selected = cases
    if tag:
        selected = [case for case in selected if tag in (case.get("tags") or []) or case.get("category") == tag]
    if limit is not None:
        selected = selected[: max(0, limit)]
    return selected


async def run_evals(
    settings: Settings,
    *,
    mock: bool = False,
    limit: int | None = None,
    tag: str | None = None,
    llm_judge_enabled: bool = False,
    compare: Path | None = None,
    dataset_path: Path | None = None,
    model: ChatModel | None = None,
) -> dict[str, Any]:
    cases = filter_cases(load_dataset(dataset_path), tag=tag, limit=limit)
    stamp = timestamp_slug()
    settings.evals_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = settings.evals_dir / f"{stamp}.jsonl"
    report_path = settings.evals_dir / f"{stamp}_report.md"
    tracer = JsonlTracer(
        jsonl_path,
        metadata={
            "kind": "eval",
            "model": "mock-llm" if mock else settings.model,
            "prompt_version": settings.prompt_version,
            "mock": mock,
            "tag": tag,
            "limit": limit,
        },
    )

    chat_model: ChatModel
    if model is not None:
        chat_model = model
    elif mock:
        chat_model = MockLLM()
    else:
        chat_model = LocalLLM(settings)

    results: list[dict[str, Any]] = []
    sample = bundled_sample_workspace()

    for case in cases:
        workspace = Path(tempfile.mkdtemp(prefix=f"eval-{case['id']}-"))
        try:
            _prepare_workspace(sample, workspace, case.get("workspace") or {})
            case_settings = Settings(
                provider=settings.provider,
                model=settings.model,
                base_url=settings.base_url,
                api_key=settings.api_key,
                workspace=workspace,
                max_steps=settings.max_steps,
                mcp_config=settings.mcp_config,
                prompt_version=settings.prompt_version,
                runs_dir=settings.runs_dir,
                data_dir=settings.data_dir,
            )
            async with MCPClientManager(case_settings) as runtime:
                agent = Agent(
                    chat_model,
                    runtime,
                    prompt_version=settings.prompt_version,
                    max_steps=settings.max_steps,
                )
                agent_result = await agent.run(case["task"])
            graded = grade_case(
                case,
                output=agent_result.output,
                tool_events=agent_result.tool_events,
                workspace=workspace,
                status=agent_result.status,
            )
            judge = None
            if llm_judge_enabled and not mock:
                judge = llm_judge(chat_model, case, agent_result.output, agent_result.tool_events)
                if not judge.get("passed"):
                    graded["passed"] = False
                    graded["failures"].append(f"llm judge: {judge.get('reason')}")
            row = {
                "type": "case",
                "timestamp": utc_now(),
                "id": case["id"],
                "category": case.get("category"),
                "tags": case.get("tags") or [],
                "task": case["task"],
                "passed": graded["passed"],
                "failures": graded["failures"],
                "called_tools": graded["called_tools"],
                "status": agent_result.status,
                "output": agent_result.output,
                "steps": agent_result.steps,
                "latency_ms": round(agent_result.latency_ms, 2),
                "judge": judge,
            }
            results.append(row)
            tracer.record(row)
        finally:
            shutil.rmtree(workspace, ignore_errors=True)

    summary = _summarize(results)
    comparison = _compare(compare, results) if compare else None
    tracer.close({"status": "completed", **summary, "compare": comparison})
    report_path.write_text(_render_report(summary, results, comparison, mock=mock, settings=settings), encoding="utf-8")
    return {
        "summary": summary,
        "results": results,
        "jsonl_path": str(jsonl_path),
        "report_path": str(report_path),
        "compare": comparison,
    }


def _prepare_workspace(sample: Path, destination: Path, overlay: dict[str, Any]) -> None:
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(sample, destination)
    if overlay.get("empty_inbox"):
        inbox = destination / "inbox"
        if inbox.is_dir():
            for path in inbox.iterdir():
                if path.is_file():
                    path.unlink()
    for relative, content in (overlay.get("files") or {}).items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    for relative in overlay.get("remove") or []:
        target = destination / relative
        if target.is_file():
            target.unlink()


def _summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    passed = sum(1 for row in results if row.get("passed"))
    by_category: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "failed": 0, "total": 0})
    for row in results:
        bucket = by_category[str(row.get("category") or "uncategorized")]
        bucket["total"] += 1
        if row.get("passed"):
            bucket["passed"] += 1
        else:
            bucket["failed"] += 1
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round((passed / total) * 100, 1) if total else 0.0,
        "by_category": dict(by_category),
    }


def _compare(previous: Path, results: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [row for row in read_jsonl(previous) if row.get("type") == "case"]
    prev = {row["id"]: row for row in rows}
    improved: list[str] = []
    regressed: list[str] = []
    for row in results:
        old = prev.get(row["id"])
        if not old:
            continue
        if row["passed"] and not old.get("passed"):
            improved.append(row["id"])
        if old.get("passed") and not row["passed"]:
            regressed.append(row["id"])
    prev_passed = sum(1 for row in rows if row.get("passed"))
    return {
        "previous": str(previous),
        "previous_passed": prev_passed,
        "previous_total": len(rows),
        "improved": improved,
        "regressed": regressed,
    }


def _render_report(
    summary: dict[str, Any],
    results: list[dict[str, Any]],
    comparison: dict[str, Any] | None,
    *,
    mock: bool,
    settings: Settings,
) -> str:
    lines = [
        "# Eval failure analysis",
        "",
        f"- Model: `{'mock-llm' if mock else settings.model}`",
        f"- Prompt version: `{settings.prompt_version}`",
        f"- Cases: {summary['total']}",
        f"- Passed: {summary['passed']}",
        f"- Failed: {summary['failed']}",
        f"- Pass rate: {summary['pass_rate']}%",
        "",
        "## Results by category",
        "",
    ]
    for category, bucket in sorted((summary.get("by_category") or {}).items()):
        lines.append(
            f"- `{category}`: {bucket['passed']}/{bucket['total']} passed, {bucket['failed']} failed"
        )
    if comparison:
        lines.extend(
            [
                "",
                "## Comparison",
                "",
                f"- Previous run: `{comparison['previous']}` "
                f"({comparison['previous_passed']}/{comparison['previous_total']})",
                f"- Improved: {', '.join(comparison['improved']) or '(none)'}",
                f"- Regressed: {', '.join(comparison['regressed']) or '(none)'}",
            ]
        )

    failures = [row for row in results if not row.get("passed")]
    lines.extend(["", "## Failures", ""])
    if not failures:
        lines.append("No failures. Every graded case passed.")
        lines.append("")
        return "\n".join(lines)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in failures:
        grouped[str(row.get("category") or "uncategorized")].append(row)
    for category, rows in grouped.items():
        lines.append(f"### {category}")
        lines.append("")
        for row in rows:
            tags = ", ".join(row.get("tags") or [])
            lines.append(f"#### {row['id']} ({tags})")
            lines.append("")
            lines.append(f"Task: {row['task']}")
            lines.append("")
            lines.append(f"Tools: {', '.join(row.get('called_tools') or []) or '(none)'}")
            lines.append("")
            for failure in row.get("failures") or []:
                lines.append(f"- {failure}")
            excerpt = (row.get("output") or "").strip().replace("\n", " ")
            if len(excerpt) > 280:
                excerpt = excerpt[:277] + "..."
            lines.append(f"- Output: {excerpt or '(empty)'}")
            lines.append("")
    return "\n".join(lines)
