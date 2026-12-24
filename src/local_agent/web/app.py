"""FastAPI application for the local agent web UI."""

from __future__ import annotations

import asyncio
import json
import os
import queue
import re
import sys
import threading
import uuid
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from local_agent import __version__
from local_agent.agent import Agent, AgentResult, chat_history_from_messages
from local_agent.config import Settings, bundled_static_dir, load_settings
from local_agent.email_mailbox import email_status
from local_agent.evals.runner import load_dataset, run_evals
from local_agent.hardware import detect_hardware
from local_agent.llm import ChatModel, LocalLLM, probe_server
from local_agent.mcp_client import MCPClientManager
from local_agent.mcp_server.server import list_builtin_tools
from local_agent.mcp_server.workspace import (
    TEXT_SUFFIXES,
    WorkspaceError,
    add_task,
    complete_task,
    ensure_workspace,
    list_tasks,
    read_file,
)
from local_agent.mock_llm import MockLLM
from local_agent.recommender import recommend_models
from local_agent.tracing import (
    JsonlTracer,
    latest_files,
    read_jsonl,
    summarize_trace,
    timestamp_slug,
)
from local_agent.updater import (
    check_for_update,
    download_and_stage_update,
    launch_windows_updater,
    schedule_process_exit,
)
from local_agent.web.schemas import EvalRunRequest, RunRequest, TaskCreateRequest

STATIC_DIR = bundled_static_dir()
SAFE_ID = re.compile(r"^[A-Za-z0-9._-]+$")
TRACE_LIST_LIMIT = 50
EVAL_LIST_LIMIT = 50


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the FastAPI app bound to a workspace and runs directory."""
    base_settings = settings or load_settings()
    ensure_workspace(base_settings.workspace)
    base_settings.traces_dir.mkdir(parents=True, exist_ok=True)
    base_settings.evals_dir.mkdir(parents=True, exist_ok=True)

    app = FastAPI(title="Local LLM Agent", version=__version__)
    app.state.settings = base_settings

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, bool]:
        """Liveness probe with no network calls or subprocesses."""
        return {"ok": True}

    @app.get("/api/status")
    async def status(
        provider: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
    ) -> dict[str, Any]:
        try:
            current = _override_settings(
                app.state.settings, provider=provider, model=model, base_url=base_url
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        probe = await asyncio.to_thread(probe_server, current)
        tools, tools_error = await _discover_tools(current)
        return {
            "ok": True,
            "connected": bool(probe.get("ok")),
            "provider": current.provider,
            "model": current.model,
            "base_url": current.base_url,
            "workspace": str(current.workspace),
            "max_steps": current.max_steps,
            "prompt_version": current.prompt_version,
            "models": probe.get("models") or [],
            "probe_error": probe.get("error"),
            "hint": probe.get("hint"),
            "tools": tools,
            "tools_error": tools_error,
            "email": email_status(connect=False),
            "version": __version__,
        }

    @app.get("/api/update/check")
    async def update_check() -> dict[str, Any]:
        result = await asyncio.to_thread(check_for_update)
        payload = result.to_dict()
        payload["ok"] = result.error is None
        return payload

    @app.post("/api/update/apply")
    async def update_apply() -> dict[str, Any]:
        result = await asyncio.to_thread(check_for_update)
        if result.error and not result.update_available:
            return {
                "ok": False,
                "status": "error",
                "error": result.error,
                "current_version": result.current_version,
            }
        if not result.update_available:
            return {
                "ok": True,
                "status": "up_to_date",
                "current_version": result.current_version,
                "latest_version": result.latest_version,
            }
        if not result.can_self_update:
            return {
                "ok": False,
                "status": "manual",
                "release_url": result.release_url,
                "latest_version": result.latest_version,
                "message": (
                    "Self-update is available in the packaged Windows .exe; "
                    "download from GitHub Releases or run git pull."
                ),
            }
        if not result.download_url:
            return {
                "ok": False,
                "status": "error",
                "error": "The latest GitHub release is missing LocalLLMAgent.exe.",
                "release_url": result.release_url,
            }
        try:
            staged = await asyncio.to_thread(
                download_and_stage_update,
                result.download_url,
                result.checksum_url,
            )
            launch_windows_updater(staged, Path(sys.executable), os.getpid())
        except Exception as exc:  # noqa: BLE001 - surface updater failures to the UI
            return {
                "ok": False,
                "status": "error",
                "error": str(exc),
                "release_url": result.release_url,
            }
        schedule_process_exit(0.8)
        return {
            "ok": True,
            "status": "restarting",
            "latest_version": result.latest_version,
        }

    @app.get("/api/hardware")
    async def hardware() -> dict[str, Any]:
        snapshot = await asyncio.to_thread(detect_hardware, app.state.settings.workspace)
        installed: list[str] = []
        try:
            probe = await asyncio.to_thread(probe_server, app.state.settings)
            if probe.get("ok"):
                installed = [str(name) for name in (probe.get("models") or [])]
        except Exception:  # noqa: BLE001 - recommendations still work if Ollama/LM Studio is offline
            installed = []
        payload = recommend_models(snapshot, installed_models=installed)
        return {
            "ok": True,
            "hardware": snapshot.to_dict(),
            "tier_label": payload["tier_label"],
            "summary": payload["hardware_summary"],
            "top_pick": payload["top_pick"],
            "recommendations": payload["recommendations"],
        }

    @app.post("/api/run")
    async def run_agent(payload: RunRequest) -> dict[str, Any]:
        try:
            current = _settings_for_run(app.state.settings, payload)
            return await _execute_run(current, payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/run/stream")
    async def run_agent_stream(payload: RunRequest) -> StreamingResponse:
        try:
            current = _settings_for_run(app.state.settings, payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        events: queue.Queue[dict[str, Any] | None] = queue.Queue()

        def emit(event: dict[str, Any]) -> None:
            events.put(event)

        def worker() -> None:
            try:
                result = asyncio.run(_execute_run(current, payload, emit=emit))
                events.put({"type": "run_complete", "result": result})
            except Exception as exc:  # noqa: BLE001 - surface run failures to the UI
                events.put({"type": "run_error", "error": str(exc)})
            finally:
                events.put(None)

        threading.Thread(target=worker, daemon=True).start()
        return StreamingResponse(_sse_events(events), media_type="text/event-stream")

    @app.get("/api/workspace")
    def workspace_index() -> dict[str, Any]:
        root = ensure_workspace(app.state.settings.workspace)
        return {
            "ok": True,
            "workspace": str(root),
            "files": _list_workspace_tree(root),
            "tasks": list_tasks(root).get("tasks") or [],
        }

    @app.get("/api/workspace/file")
    def workspace_file(path: str = Query(..., min_length=1)) -> dict[str, Any]:
        root = app.state.settings.workspace
        try:
            payload = read_file(root, path)
        except WorkspaceError as exc:
            raise _workspace_http_error(exc) from exc
        suffix = Path(payload["path"]).suffix.lower()
        payload["kind"] = "markdown" if suffix == ".md" else "text"
        payload["previewable"] = suffix in TEXT_SUFFIXES or suffix == ""
        return payload

    @app.post("/api/workspace/tasks")
    def create_task(payload: TaskCreateRequest) -> dict[str, Any]:
        root = ensure_workspace(app.state.settings.workspace)
        try:
            return add_task(
                root,
                payload.title,
                priority=payload.priority,
                tags=payload.tags,
                due=payload.due,
                notes=payload.notes,
            )
        except WorkspaceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/workspace/tasks/{task_id}/complete")
    def finish_task(task_id: str) -> dict[str, Any]:
        root = ensure_workspace(app.state.settings.workspace)
        try:
            return complete_task(root, task_id)
        except WorkspaceError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/traces")
    def list_traces(limit: int = Query(TRACE_LIST_LIMIT, ge=1, le=200)) -> dict[str, Any]:
        traces_dir = app.state.settings.traces_dir
        rows = []
        for path in latest_files(traces_dir, "*.jsonl", limit=limit):
            summary = summarize_trace(path)
            rows.append(_trace_summary(path, summary))
        return {"ok": True, "traces": rows}

    @app.get("/api/traces/{trace_id}")
    def get_trace(trace_id: str) -> dict[str, Any]:
        path = _safe_file(app.state.settings.traces_dir, trace_id, ".jsonl")
        events = read_jsonl(path)
        return {
            "ok": True,
            "id": path.stem,
            "path": str(path),
            "summary": _trace_summary(path, summarize_trace(path)),
            "events": events,
        }

    @app.get("/api/evals")
    def list_eval_runs(limit: int = Query(EVAL_LIST_LIMIT, ge=1, le=200)) -> dict[str, Any]:
        evals_dir = app.state.settings.evals_dir
        runs = [_eval_summary(path) for path in latest_files(evals_dir, "*.jsonl", limit=limit)]
        tags = sorted({tag for case in load_dataset() for tag in (case.get("tags") or []) if tag})
        return {"ok": True, "runs": runs, "tags": tags}

    @app.get("/api/evals/{eval_id}")
    def get_eval_run(eval_id: str) -> dict[str, Any]:
        path = _safe_file(app.state.settings.evals_dir, eval_id, ".jsonl")
        summary = _eval_summary(path)
        events = read_jsonl(path)
        cases = [row for row in events if row.get("type") == "case"]
        report_path = path.with_name(f"{path.stem}_report.md")
        report = report_path.read_text(encoding="utf-8") if report_path.is_file() else ""
        return {
            "ok": True,
            **summary,
            "cases": cases,
            "report": report,
            "report_path": str(report_path) if report_path.is_file() else None,
        }

    @app.post("/api/evals/run")
    async def trigger_evals(payload: EvalRunRequest) -> dict[str, Any]:
        try:
            current = _override_settings(
                app.state.settings,
                provider=payload.provider,
                model=payload.model,
                base_url=payload.base_url,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        result = await run_evals(
            current,
            mock=payload.mock,
            limit=payload.limit,
            tag=payload.tag,
            llm_judge_enabled=payload.llm_judge,
        )
        eval_id = Path(result["jsonl_path"]).stem
        report = Path(result["report_path"]).read_text(encoding="utf-8")
        return {
            "ok": True,
            "id": eval_id,
            "summary": result["summary"],
            "results": result["results"],
            "jsonl_path": result["jsonl_path"],
            "report_path": result["report_path"],
            "report": report,
        }

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def _override_settings(
    settings: Settings,
    *,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    max_steps: int | None = None,
) -> Settings:
    if not any([provider, model, base_url, max_steps is not None]):
        return settings
    return load_settings(
        provider=provider or settings.provider,
        model=model or settings.model,
        base_url=base_url or settings.base_url,
        workspace=settings.workspace,
        max_steps=max_steps if max_steps is not None else settings.max_steps,
        mcp_config=settings.mcp_config,
        prompt_version=settings.prompt_version,
        runs_dir=settings.runs_dir,
        api_key=settings.api_key,
    )


def _settings_for_run(settings: Settings, payload: RunRequest) -> Settings:
    return _override_settings(
        settings,
        provider=payload.provider,
        model=payload.model,
        base_url=payload.base_url,
        max_steps=payload.max_steps,
    )


async def _discover_tools(settings: Settings) -> tuple[list[dict[str, Any]], str | None]:
    """List tools for the UI without spawning the frozen onefile MCP server."""
    try:
        tools = await list_builtin_tools()
    except Exception as exc:  # noqa: BLE001 - status should still render if MCP fails
        return [], str(exc)

    if not settings.mcp_config.is_file():
        return tools, None

    try:
        async with MCPClientManager(settings, include_builtin=False) as runtime:
            tools.extend(
                {
                    "name": tool.name,
                    "server": tool.server,
                    "description": tool.description,
                }
                for tool in runtime.list_tools()
            )
            return tools, None
    except Exception as exc:  # noqa: BLE001 - builtin tools should still render
        return tools, str(exc)


async def _execute_run(
    settings: Settings,
    payload: RunRequest,
    *,
    emit: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    prompt = payload.prompt.strip()
    if not prompt:
        raise ValueError("Prompt must not be empty.")

    mock_delay = 0.45 if payload.mock and emit is not None else 0.0
    model: ChatModel = MockLLM(step_delay=mock_delay) if payload.mock else LocalLLM(settings)
    trace_path = _unique_trace_path(settings.traces_dir)
    tracer = JsonlTracer(
        trace_path,
        metadata={
            "model": model.model,
            "provider": "mock" if payload.mock else settings.provider,
            "prompt_version": settings.prompt_version,
            "workspace": str(settings.workspace),
            "task": prompt,
            "dry_run": payload.dry_run,
            "mock": payload.mock,
        },
    )
    sink: JsonlTracer | _FanoutTracer = tracer
    if emit is not None:
        sink = _FanoutTracer(tracer, emit)

    async with MCPClientManager(settings) as runtime:
        agent = Agent(
            model,
            runtime,
            prompt_version=settings.prompt_version,
            max_steps=settings.max_steps,
            dry_run=payload.dry_run,
            confirm=None,
            tracer=sink,
        )
        result = await agent.run(prompt, history=payload.history)

    return _serialize_run(result, settings=settings, payload=payload, model_name=model.model)


def _serialize_run(
    result: AgentResult,
    *,
    settings: Settings,
    payload: RunRequest,
    model_name: str,
) -> dict[str, Any]:
    trace_id = Path(result.trace_path).stem if result.trace_path else None
    history = chat_history_from_messages(result.messages)
    return {
        "ok": result.status == "completed",
        "status": result.status,
        "output": result.output,
        "steps": result.steps,
        "tool_events": result.tool_events,
        "latency_ms": round(result.latency_ms, 2),
        "usage": result.usage,
        "trace_id": trace_id,
        "trace_path": result.trace_path,
        "used_fallback_parser": result.used_fallback_parser,
        "provider": "mock" if payload.mock else settings.provider,
        "model": model_name,
        "dry_run": payload.dry_run,
        "mock": payload.mock,
        "history": history,
    }


def _unique_trace_path(traces_dir: Path) -> Path:
    traces_dir.mkdir(parents=True, exist_ok=True)
    return traces_dir / f"run_{timestamp_slug()}_{uuid.uuid4().hex[:8]}.jsonl"


def _list_workspace_tree(root: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    root_resolved = root.resolve()
    for path in sorted(root_resolved.rglob("*")):
        resolved = path.resolve()
        try:
            relative = resolved.relative_to(root_resolved)
        except ValueError:
            continue
        if any(part.startswith(".") for part in relative.parts):
            continue
        items.append(
            {
                "path": relative.as_posix(),
                "type": "dir" if resolved.is_dir() else "file",
                "bytes": resolved.stat().st_size if resolved.is_file() else None,
            }
        )
    return items


def _trace_summary(path: Path, summary: dict[str, Any]) -> dict[str, Any]:
    tools = summary.get("tools") or []
    return {
        "id": path.stem,
        "path": str(path),
        "timestamp": summary.get("timestamp"),
        "model": summary.get("model"),
        "task": summary.get("task"),
        "status": summary.get("status"),
        "steps": summary.get("steps"),
        "latency_ms": summary.get("latency_ms"),
        "tools": tools,
        "step_count": summary.get("steps") or len(tools),
        "output": summary.get("output"),
    }


def _eval_summary(path: Path) -> dict[str, Any]:
    events = read_jsonl(path)
    header = next((row for row in events if row.get("type") == "trace_header"), {})
    final = next((row for row in reversed(events) if row.get("type") == "final"), {})
    cases = [row for row in events if row.get("type") == "case"]
    total = int(final.get("total") or len(cases))
    passed = int(final.get("passed") or sum(1 for row in cases if row.get("passed")))
    failed = int(final.get("failed") or max(0, total - passed))
    pass_rate = final.get("pass_rate")
    if pass_rate is None:
        pass_rate = round((passed / total) * 100, 1) if total else 0.0
    return {
        "id": path.stem,
        "path": str(path),
        "timestamp": header.get("timestamp"),
        "model": header.get("model"),
        "mock": bool(header.get("mock")),
        "tag": header.get("tag"),
        "limit": header.get("limit"),
        "prompt_version": header.get("prompt_version"),
        "total": total,
        "passed": passed,
        "failed": failed,
        "pass_rate": pass_rate,
        "by_category": final.get("by_category") or {},
        "status": final.get("status") or "completed",
    }


def _safe_file(directory: Path, item_id: str, suffix: str) -> Path:
    if not item_id or not SAFE_ID.fullmatch(item_id) or ".." in item_id:
        raise HTTPException(status_code=400, detail="Invalid identifier.")
    directory_resolved = directory.resolve()
    candidate = (directory_resolved / f"{item_id}{suffix}").resolve()
    try:
        candidate.relative_to(directory_resolved)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid identifier.") from exc
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="Not found.")
    return candidate


def _workspace_http_error(exc: WorkspaceError) -> HTTPException:
    message = str(exc)
    status = 404 if "not found" in message.lower() or "is not a file" in message.lower() else 400
    return HTTPException(status_code=status, detail=message)


async def _sse_events(events: queue.Queue[dict[str, Any] | None]) -> AsyncIterator[str]:
    while True:
        item = await asyncio.to_thread(events.get)
        if item is None:
            break
        yield f"data: {json.dumps(item, ensure_ascii=False, default=str)}\n\n"


class _FanoutTracer:
    """Write JSONL traces and forward the same events to an SSE listener."""

    def __init__(self, inner: JsonlTracer, emit: Callable[[dict[str, Any]], None]) -> None:
        self.inner = inner
        self.emit = emit
        self.path = inner.path

    def record(self, event: dict[str, Any]) -> None:
        self.inner.record(event)
        self.emit(event)

    def close(self, final: dict[str, Any]) -> None:
        self.inner.close(final)
        self.emit({"type": "final", **final})
