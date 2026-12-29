"""FastAPI application for the local agent web UI."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import queue
import re
import sys
import threading
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from local_agent import __version__
from local_agent.agent import Agent, AgentResult, chat_history_from_messages, sanitize_history
from local_agent.backup import create_backup, restore_backup
from local_agent.comfyui import (
    DEFAULT_COMFYUI_URL,
    ComfyUIError,
    build_workflow,
    describe_unet_pairing,
    get_comfyui_manager,
    infer_family,
    list_saved_images,
    pick_unet_assets,
    probe_comfyui,
    public_workflow,
    resolve_comfyui_url,
    run_workflow,
    save_comfyui_config,
    save_local_image,
    scan_comfy_assets,
    upload_image,
)
from local_agent.compaction import (
    compact_history,
    default_compact_at,
    estimate_breakdown,
    resolve_context_window,
)
from local_agent.config import Settings, bundled_static_dir, load_settings
from local_agent.connectors.dashboard import DashboardConnector
from local_agent.connectors.gateway import Gateway
from local_agent.email_mailbox import (
    MailboxError,
    disconnect_imap_account,
    email_status,
    save_imap_account,
)
from local_agent.evals.runner import load_dataset, run_evals
from local_agent.gmail_oauth import (
    GmailOAuthError,
    disconnect_gmail,
    exchange_code,
    google_status,
    save_client_config,
    start_oauth,
)
from local_agent.hardware import detect_hardware
from local_agent.live import run_live_turn
from local_agent.llm import ChatModel, LocalLLM, probe_server, pull_ollama_model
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
from local_agent.prompts import load_system_prompt
from local_agent.recommender import recommend_models
from local_agent.reels.detection import detect_reel_models
from local_agent.reels.frame_text import (
    format_photo_frames,
    generate_photo_frame_texts,
    llm_disabled,
    parse_photo_frame_descriptions,
)
from local_agent.reels.models import (
    ReelFrameExportRequest,
    ReelFramePasteRequest,
    ReelFrameTextRequest,
    ReelRequest,
)
from local_agent.reels.pipeline import (
    ReelJobManager,
    resolve_reel_reference,
    save_reel_reference,
    settings_for_reel_llm,
)
from local_agent.reels.recommendations import install_piper_voice, recommend_reels_setup
from local_agent.runtime import AgentRuntime
from local_agent.sandbox.base import SandboxLimits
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
from local_agent.web.schemas import (
    BackupRestoreRequest,
    ComfyConfigRequest,
    ComfyEnhanceRequest,
    ComfyGenerateRequest,
    ComfyLaunchRequest,
    ComfyUploadRequest,
    ConnectorMessageRequest,
    ContextUsageRequest,
    EvalRunRequest,
    GoogleClientRequest,
    ImapAccountRequest,
    MemoryWriteRequest,
    PiperVoiceInstallRequest,
    PullModelRequest,
    ReelReferenceUploadRequest,
    RunRequest,
    SandboxRunRequest,
    ScheduleRequest,
    SubagentScriptRequest,
    SubagentSpawnRequest,
    TaskCreateRequest,
    WorkspaceClearRequest,
)

STATIC_DIR = bundled_static_dir()
SAFE_ID = re.compile(r"^[A-Za-z0-9._-]+$")
TRACE_LIST_LIMIT = 50
EVAL_LIST_LIMIT = 50


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the FastAPI app bound to a workspace and runs directory."""
    base_settings = settings or load_settings(live=True)
    if not base_settings.live_mailbox:
        base_settings.live_mailbox = True
    ensure_workspace(base_settings.workspace)
    base_settings.traces_dir.mkdir(parents=True, exist_ok=True)
    base_settings.evals_dir.mkdir(parents=True, exist_ok=True)
    base_settings.images_dir.mkdir(parents=True, exist_ok=True)

    runtime = AgentRuntime(base_settings)
    gateway = Gateway(runtime)
    dashboard = DashboardConnector()
    dashboard.start(gateway)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        runtime.start_background(telegram=True)
        try:
            yield
        finally:
            runtime.stop_background()
            dashboard.stop()

    app = FastAPI(title="Local LLM Agent", version=__version__, lifespan=lifespan)
    app.state.settings = base_settings
    app.state.reels = ReelJobManager(base_settings)
    app.state.comfyui = get_comfyui_manager()
    app.state.runtime = runtime
    app.state.gateway = gateway
    app.state.dashboard = dashboard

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
            "google": google_status(),
            "context_window": current.context_window,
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

    @app.post("/api/hardware/pull")
    async def hardware_pull(payload: PullModelRequest) -> dict[str, Any]:
        try:
            result = await asyncio.to_thread(pull_ollama_model, app.state.settings, payload.model)
        except Exception as exc:  # noqa: BLE001 - surface pull failures to Settings
            return {
                "ok": False,
                "error": str(exc),
                "hint": "Start Ollama (`ollama serve`) and try Install again.",
            }
        return result

    @app.get("/api/auth/google/status")
    def google_auth_status() -> dict[str, Any]:
        return google_status()

    @app.post("/api/auth/google/client")
    def google_auth_client(payload: GoogleClientRequest) -> dict[str, Any]:
        try:
            saved = save_client_config(client_id=payload.client_id, client_secret=payload.client_secret)
        except GmailOAuthError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, **saved, **google_status()}

    @app.post("/api/auth/google/start")
    async def google_auth_start(request: Request) -> dict[str, Any]:
        redirect_uri = str(request.base_url).rstrip("/") + "/api/auth/google/callback"
        client_id = None
        client_secret = None
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001 - empty body is allowed when the client id is already saved
            body = {}
        if isinstance(body, dict):
            client_id = body.get("client_id")
            client_secret = body.get("client_secret")
        open_browser = str(body.get("open_browser", True)).lower() not in {"0", "false", "no"}
        try:
            return start_oauth(
                redirect_uri=redirect_uri,
                client_id=client_id,
                client_secret=client_secret,
                open_browser=open_browser,
            )
        except GmailOAuthError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/auth/google/callback")
    def google_auth_callback(
        code: str | None = None,
        state: str | None = None,
        error: str | None = None,
    ) -> HTMLResponse:
        if error:
            return HTMLResponse(_oauth_result_page(False, f"Google sign-in failed: {error}"), status_code=400)
        if not code or not state:
            return HTMLResponse(_oauth_result_page(False, "Missing OAuth code or state."), status_code=400)
        try:
            tokens = exchange_code(code=code, state=state)
        except GmailOAuthError as exc:
            return HTMLResponse(_oauth_result_page(False, str(exc)), status_code=400)
        email = tokens.get("email") or "your Google account"
        return HTMLResponse(
            _oauth_result_page(True, f"Connected as {email}. You can close this tab and return to Local LLM Agent.")
        )

    @app.post("/api/auth/google/disconnect")
    def google_auth_disconnect() -> dict[str, Any]:
        return disconnect_gmail()

    @app.get("/api/email/status")
    def mailbox_status() -> dict[str, Any]:
        return email_status(connect=False)

    @app.post("/api/email/imap")
    def save_imap(payload: ImapAccountRequest) -> dict[str, Any]:
        try:
            saved = save_imap_account(
                user=payload.user,
                password=payload.password,
                host=payload.host,
                port=payload.port,
                folder=payload.folder,
                use_ssl=payload.ssl,
            )
        except MailboxError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "imap": saved, "email": email_status(connect=False)}

    @app.post("/api/email/imap/disconnect")
    def imap_disconnect() -> dict[str, Any]:
        disconnect_imap_account()
        return {"ok": True, "email": email_status(connect=False)}

    @app.post("/api/context/usage")
    async def context_usage(payload: ContextUsageRequest) -> dict[str, Any]:
        window = resolve_context_window(payload.context_window or app.state.settings.context_window)
        compact_at = payload.compact_at_tokens or default_compact_at(window)
        tools: list[dict[str, Any]] = []
        try:
            discovered, _error = await _discover_tools(app.state.settings)
            tools = [
                {"type": "function", "function": {"name": item.get("name"), "description": item.get("description")}}
                for item in discovered
            ]
        except Exception:  # noqa: BLE001 - usage can still be estimated without tools
            tools = []
        history = sanitize_history(payload.history)
        breakdown = estimate_breakdown(
            system_prompt=load_system_prompt(app.state.settings.prompt_version),
            tools=tools,
            messages=history,
            prompt=payload.prompt,
            context_window=window,
            compact_at_tokens=compact_at,
        )
        return {"ok": True, "context_usage": breakdown}

    @app.post("/api/context/compact")
    async def context_compact(payload: ContextUsageRequest) -> dict[str, Any]:
        try:
            current = _override_settings(
                app.state.settings,
                provider=payload.provider,
                model=payload.model,
                base_url=payload.base_url,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        window = resolve_context_window(payload.context_window or current.context_window)
        compact_at = payload.compact_at_tokens or default_compact_at(window)
        history = sanitize_history(payload.history)
        before = estimate_breakdown(
            system_prompt=load_system_prompt(current.prompt_version),
            messages=history,
            prompt=payload.prompt,
            context_window=window,
            compact_at_tokens=compact_at,
        )
        model: ChatModel | None
        try:
            model = LocalLLM(current, context_window=window)
        except Exception:  # noqa: BLE001 - fallback compaction still works
            model = None
        compacted, summary = await asyncio.to_thread(compact_history, history, model=model)
        after = estimate_breakdown(
            system_prompt=load_system_prompt(current.prompt_version),
            messages=compacted,
            prompt=payload.prompt,
            context_window=window,
            compact_at_tokens=compact_at,
        )
        return {
            "ok": True,
            "history": compacted,
            "summary": summary,
            "before_tokens": before["used"],
            "after_tokens": after["used"],
            "context_usage": after,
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
        files = _list_workspace_tree(root)
        images = list_saved_images(app.state.settings.images_dir)
        reels = [item.model_dump() for item in app.state.reels.history(limit=200)]
        return {
            "ok": True,
            "workspace": str(root),
            "files": files,
            "tasks": list_tasks(root).get("tasks") or [],
            "sections": _workspace_sections(files, images, reels),
        }

    @app.post("/api/workspace/clear")
    def workspace_clear(payload: WorkspaceClearRequest) -> dict[str, Any]:
        section = (payload.section or "").strip().lower()
        if section not in {"chat", "image", "reels"}:
            raise HTTPException(status_code=400, detail="Section must be chat, image, or reels.")
        root = ensure_workspace(app.state.settings.workspace)
        if section == "chat":
            removed = _clear_chat_workspace(root)
        elif section == "image":
            removed = _clear_generated_images(app.state.settings.images_dir)
        else:
            removed = app.state.reels.clear_all()
        files = _list_workspace_tree(root)
        images = list_saved_images(app.state.settings.images_dir)
        reels = [item.model_dump() for item in app.state.reels.history(limit=200)]
        return {
            "ok": True,
            "section": section,
            "removed": removed,
            "files": files,
            "tasks": list_tasks(root).get("tasks") or [],
            "sections": _workspace_sections(files, images, reels),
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
        if not payload.mock:
            probe = probe_server(current)
            if not probe.get("ok"):
                detail = probe.get("hint") or probe.get("error") or "No local model is running."
                raise HTTPException(status_code=503, detail=str(detail))
        try:
            result = await run_evals(
                current,
                mock=payload.mock,
                limit=payload.limit,
                tag=payload.tag,
                llm_judge_enabled=payload.llm_judge,
            )
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001 - surface live eval failures to the UI
            raise HTTPException(status_code=502, detail=f"Eval run failed: {exc}") from exc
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

    @app.get("/api/comfyui/status")
    async def comfyui_status(url: str | None = None) -> dict[str, Any]:
        try:
            resolved = resolve_comfyui_url(url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        payload = await asyncio.to_thread(probe_comfyui, resolved)
        assets = await asyncio.to_thread(scan_comfy_assets, resolved)
        payload["default_url"] = DEFAULT_COMFYUI_URL
        payload["controlnets"] = payload.get("controlnets") or assets.get("controlnets") or []
        payload["upscalers"] = payload.get("upscalers") or assets.get("upscalers") or []
        payload["text_encoders"] = payload.get("text_encoders") or payload.get("clips") or []
        if not payload.get("connected"):
            payload["checkpoints"] = assets.get("checkpoints") or []
            payload["diffusion_models"] = assets.get("diffusion_models") or []
            payload["loras"] = assets.get("loras") or []
            payload["vaes"] = assets.get("vaes") or []
            payload["clips"] = assets.get("clips") or []
            payload["text_encoders"] = assets.get("text_encoders") or []
        payload["folders"] = assets.get("folders") or {}
        payload["missing_hints"] = assets.get("missing_hints") or []
        manager = app.state.comfyui.config_payload()
        payload["managed_running"] = manager.get("managed_running")
        payload["launcher_status"] = manager.get("status")
        return payload

    @app.get("/api/comfyui/pairing")
    async def comfyui_pairing(
        model: str,
        model_type: str = "unet",
        url: str | None = None,
        vae: str | None = None,
        clip: str | None = None,
    ) -> dict[str, Any]:
        try:
            resolved = resolve_comfyui_url(url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        assets = await asyncio.to_thread(scan_comfy_assets, resolved)
        family = _family_for_model(assets, model) if model_type == "unet" else infer_family(model)
        pairing = describe_unet_pairing(
            family=family,
            vaes=list(assets.get("vaes") or []),
            clips=list(assets.get("clips") or assets.get("text_encoders") or []),
            vae=vae,
            clip=clip,
        )
        pairing["ok"] = pairing.get("error") is None
        pairing["model"] = model
        pairing["model_type"] = model_type
        pairing["connected"] = bool(assets.get("connected"))
        return pairing

    @app.get("/api/comfyui/config")
    async def comfyui_config() -> dict[str, Any]:
        return await asyncio.to_thread(app.state.comfyui.config_payload)

    @app.post("/api/comfyui/config")
    async def comfyui_save_config(payload: ComfyConfigRequest) -> dict[str, Any]:
        if payload.comfyui_url:
            try:
                resolve_comfyui_url(payload.comfyui_url)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        await asyncio.to_thread(
            save_comfyui_config,
            comfyui_dir=payload.comfyui_dir,
            comfyui_models_dir=payload.comfyui_models_dir,
            comfyui_url=payload.comfyui_url,
            comfyui_extra_args=payload.comfyui_extra_args,
        )
        return await asyncio.to_thread(app.state.comfyui.config_payload)

    @app.post("/api/comfyui/launch")
    async def comfyui_launch(payload: ComfyLaunchRequest | None = None) -> dict[str, Any]:
        body = payload or ComfyLaunchRequest()
        wait_seconds = 25.0 if body.wait_seconds is None else float(body.wait_seconds)
        try:
            return await asyncio.to_thread(
                app.state.comfyui.launch,
                body.comfyui_dir,
                body.comfyui_models_dir,
                body.extra_args,
                wait_seconds=wait_seconds,
            )
        except ComfyUIError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/comfyui/stop")
    async def comfyui_stop() -> dict[str, Any]:
        return await asyncio.to_thread(app.state.comfyui.stop)

    @app.get("/api/comfyui/assets")
    async def comfyui_assets(url: str | None = None) -> dict[str, Any]:
        try:
            resolved = resolve_comfyui_url(url) if url else None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return await asyncio.to_thread(scan_comfy_assets, resolved)

    @app.post("/api/comfyui/upload")
    async def comfyui_upload(payload: ComfyUploadRequest) -> dict[str, Any]:
        try:
            resolved = resolve_comfyui_url(payload.comfyui_url)
            image_bytes, content_type = _decode_data_url(payload.data_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        local_name = save_local_image(
            app.state.settings.images_dir,
            payload.filename,
            image_bytes,
            prefix="source",
        )
        try:
            uploaded = await asyncio.to_thread(
                upload_image,
                resolved,
                local_name,
                image_bytes,
                content_type,
            )
        except ComfyUIError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {
            "ok": True,
            "comfy_name": uploaded["name"],
            "preview_url": f"/api/comfyui/images/{local_name}",
            "filename": local_name,
            "subfolder": uploaded.get("subfolder") or "",
            "type": uploaded.get("type") or "input",
        }

    @app.post("/api/comfyui/generate")
    async def comfyui_generate(payload: ComfyGenerateRequest) -> dict[str, Any]:
        try:
            resolved = resolve_comfyui_url(payload.comfyui_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        prompt = payload.prompt.strip()
        if not prompt and not payload.custom_workflow_json:
            raise HTTPException(status_code=400, detail="Prompt must not be empty.")
        if not payload.model and not payload.custom_workflow_json:
            raise HTTPException(status_code=400, detail="Choose a checkpoint or diffusion model.")
        catalog = await asyncio.to_thread(probe_comfyui, resolved)
        if not catalog.get("connected"):
            raise HTTPException(
                status_code=503,
                detail=catalog.get("hint") or catalog.get("error") or "ComfyUI is offline.",
            )
        vae = payload.vae
        clip = payload.clip
        clips: list[str] = []
        if payload.model_type == "unet" and not payload.custom_workflow_json:
            assets = await asyncio.to_thread(scan_comfy_assets, resolved)
            try:
                vae, clip, clips = pick_unet_assets(
                    family=_family_for_model(assets, payload.model) or _family_for_model(catalog, payload.model),
                    vaes=list(assets.get("vaes") or catalog.get("vaes") or []),
                    clips=list(assets.get("clips") or catalog.get("clips") or []),
                    vae=payload.vae,
                    clip=payload.clip,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            workflow = build_workflow(
                prompt=prompt,
                negative_prompt=payload.negative_prompt,
                model=payload.model,
                model_type=payload.model_type or "checkpoint",
                loras=[item.model_dump() for item in payload.loras],
                source_image=payload.source_image,
                quality=payload.quality,
                aspect=payload.aspect,
                batch_size=payload.batch_size,
                steps=payload.steps,
                cfg=payload.cfg,
                denoise=payload.denoise,
                sampler_name=payload.sampler_name,
                scheduler=payload.scheduler,
                seed=payload.seed,
                custom_workflow_json=payload.custom_workflow_json,
                vae=vae,
                clip=clip,
                clips=clips,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        meta = workflow.get("_meta") or {}
        metadata = {
            "prompt": prompt,
            "negative_prompt": payload.negative_prompt,
            "model": payload.model,
            "model_type": payload.model_type,
            "loras": [item.model_dump() for item in payload.loras],
            "source_image": payload.source_image,
            "seed": meta.get("seed", payload.seed),
            "quality": payload.quality,
            "aspect": payload.aspect,
            "denoise": meta.get("denoise", payload.denoise),
            "steps": meta.get("steps", payload.steps),
            "cfg": meta.get("cfg", payload.cfg),
            "sampler_name": payload.sampler_name,
            "scheduler": payload.scheduler,
            "batch_size": payload.batch_size,
            "comfyui_url": resolved,
            "vae": vae,
            "clip": clip,
            "clips": clips,
            "clip_type": meta.get("clip_type"),
            "family": meta.get("family"),
        }
        try:
            result = await asyncio.to_thread(
                run_workflow,
                resolved,
                workflow,
                app.state.settings.images_dir,
                metadata=metadata,
            )
        except ComfyUIError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {
            "ok": True,
            "prompt_id": result["prompt_id"],
            "images": result["images"],
            "workflow": public_workflow(workflow),
        }

    @app.get("/api/comfyui/history")
    def comfyui_history() -> dict[str, Any]:
        images = list_saved_images(app.state.settings.images_dir)
        generated = [
            item
            for item in images
            if not str(item.get("filename") or "").startswith("source_")
        ]
        return {"ok": True, "images": generated}

    @app.get("/api/comfyui/images/{filename}")
    def comfyui_image(filename: str) -> FileResponse:
        path = _safe_image_file(app.state.settings.images_dir, filename)
        media = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".gif": "image/gif",
        }.get(path.suffix.lower(), "application/octet-stream")
        return FileResponse(path, media_type=media)

    @app.post("/api/comfyui/enhance-prompt")
    async def comfyui_enhance_prompt(payload: ComfyEnhanceRequest) -> dict[str, Any]:
        try:
            current = _override_settings(
                app.state.settings,
                provider=payload.provider,
                model=payload.model,
                base_url=payload.base_url,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        probe = await asyncio.to_thread(probe_server, current)
        if not probe.get("ok"):
            return {
                "ok": False,
                "error": probe.get("error") or "No local LLM is running.",
                "hint": probe.get("hint") or "Start Ollama or LM Studio, then try Enhance again.",
                "prompt": payload.prompt,
            }
        try:
            enhanced = await asyncio.to_thread(_enhance_image_prompt, current, payload)
        except Exception as exc:  # noqa: BLE001 - surface local LLM failures to the UI
            return {
                "ok": False,
                "error": str(exc),
                "hint": "Start Ollama or LM Studio, then try Enhance again.",
                "prompt": payload.prompt,
            }
        return {"ok": True, "prompt": enhanced, "original": payload.prompt}

    @app.get("/api/reels/capabilities")
    async def reels_capabilities() -> dict[str, Any]:
        payload = await asyncio.to_thread(app.state.reels.capabilities)
        catalog = await asyncio.to_thread(scan_comfy_assets)
        recommendations = await asyncio.to_thread(recommend_reels_setup, comfy_catalog=catalog)
        dumped = payload.model_dump()
        dumped["comfyui"] = {
            "connected": bool(catalog.get("connected")),
            "checkpoints": catalog.get("checkpoints") or [],
            "diffusion_models": catalog.get("diffusion_models") or [],
            "loras": catalog.get("loras") or [],
            "vaes": catalog.get("vaes") or [],
            "clips": catalog.get("clips") or catalog.get("text_encoders") or [],
            "controlnets": catalog.get("controlnets") or [],
            "upscalers": catalog.get("upscalers") or [],
            "text_encoders": catalog.get("text_encoders") or catalog.get("clips") or [],
        }
        return {"ok": True, **dumped, "recommendations": recommendations}

    @app.get("/api/reels/detect")
    async def reels_detect(
        tone: str = Query(default="energetic"),
        duration_seconds: int = Query(default=30, ge=15, le=45),
        visual_style: str | None = Query(default=None),
    ) -> dict[str, Any]:
        payload = await asyncio.to_thread(
            detect_reel_models,
            app.state.settings,
            tone=tone,
            duration_seconds=duration_seconds,
            visual_style=visual_style,
        )
        return payload

    @app.get("/api/reels/recommendations")
    async def reels_recommendations() -> dict[str, Any]:
        catalog = await asyncio.to_thread(probe_comfyui)
        payload = await asyncio.to_thread(recommend_reels_setup, comfy_catalog=catalog)
        return {"ok": True, **payload}

    @app.post("/api/reels/voices/install")
    async def reels_install_voice(payload: PiperVoiceInstallRequest) -> dict[str, Any]:
        try:
            result = await asyncio.to_thread(install_piper_voice, payload.voice_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - surface download failures to the UI
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return result

    @app.post("/api/reels/plan")
    async def reels_plan(payload: ReelRequest) -> dict[str, Any]:
        try:
            plan = await asyncio.to_thread(app.state.reels.plan, payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "plan": plan.model_dump()}

    @app.post("/api/reels/frames/export")
    async def reels_export_frames(payload: ReelFrameExportRequest) -> dict[str, Any]:
        text = format_photo_frames(
            payload.frames,
            tone=payload.tone,
            duration_seconds=payload.duration_seconds,
            visual_style=payload.visual_style,
            hook=payload.hook,
            body=payload.body,
            cta=payload.cta,
        )
        return {"ok": True, "text": text, "frame_count": len(payload.frames)}

    @app.post("/api/reels/frames/parse")
    async def reels_parse_frames(payload: ReelFramePasteRequest) -> dict[str, Any]:
        try:
            descriptions = parse_photo_frame_descriptions(payload.text, payload.frame_count)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "descriptions": descriptions}

    @app.post("/api/reels/frames/generate")
    async def reels_generate_frame_text(payload: ReelFrameTextRequest) -> dict[str, Any]:
        if llm_disabled(payload.llm_model):
            raise HTTPException(
                status_code=400,
                detail="Turn on Local LLM (Prompt Enhancer) to generate photo-frame text.",
            )
        try:
            current = settings_for_reel_llm(
                app.state.settings,
                llm_model=payload.llm_model,
                provider=payload.provider,
                model=payload.model,
                base_url=payload.base_url,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        probe = await asyncio.to_thread(probe_server, current)
        if not probe.get("ok"):
            return {
                "ok": False,
                "error": probe.get("error") or "No local LLM is running.",
                "hint": probe.get("hint") or "Start Ollama, LM Studio, or another OpenAI-compatible local server.",
                "frames": [],
            }
        try:
            frames = await asyncio.to_thread(generate_photo_frame_texts, payload, current)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - surface local LLM failures to the UI
            return {
                "ok": False,
                "error": str(exc),
                "hint": "Start Ollama or LM Studio, then try generating photo-frame text again.",
                "frames": [],
            }
        return {"ok": True, "frames": frames, "model": current.model, "provider": current.provider}

    @app.post("/api/reels/references")
    async def reels_upload_reference(payload: ReelReferenceUploadRequest) -> dict[str, Any]:
        try:
            image_bytes, _content_type = _decode_data_url(payload.data_url)
            saved = await asyncio.to_thread(
                save_reel_reference,
                app.state.settings.workspace,
                payload.filename,
                image_bytes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, **saved}

    @app.get("/api/reels/references/{ref_id}")
    def reels_reference_image(ref_id: str) -> FileResponse:
        try:
            path = resolve_reel_reference(app.state.settings.workspace, ref_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid identifier.") from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Reference screenshot not found.") from exc
        media = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".gif": "image/gif",
        }.get(path.suffix.lower(), "application/octet-stream")
        return FileResponse(path, media_type=media)

    @app.post("/api/reels/generate")
    async def reels_generate(payload: ReelRequest) -> dict[str, Any]:
        try:
            for ref_id in payload.reference_ids:
                resolve_reel_reference(app.state.settings.workspace, ref_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        status = app.state.reels.start(payload)
        return {"ok": True, **status.model_dump()}

    @app.get("/api/reels/jobs/{job_id}")
    def reels_job(job_id: str) -> dict[str, Any]:
        try:
            status = app.state.reels.get(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid identifier.") from exc
        if status is None:
            raise HTTPException(status_code=404, detail="Reel job not found.")
        return {"ok": True, **status.model_dump()}

    @app.get("/api/reels/history")
    def reels_history() -> dict[str, Any]:
        jobs = [item.model_dump() for item in app.state.reels.history()]
        return {"ok": True, "jobs": jobs}

    @app.get("/api/reels/jobs/{job_id}/frames/{index}")
    def reels_frame_image(job_id: str, index: int) -> FileResponse:
        try:
            path = app.state.reels.frame_path(job_id, index)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid identifier.") from exc
        if path is None:
            raise HTTPException(status_code=404, detail="Reel frame not found.")
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/reels/jobs/{job_id}/poster")
    def reels_poster(job_id: str) -> FileResponse:
        try:
            path = app.state.reels.poster_path(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid identifier.") from exc
        if path is None:
            raise HTTPException(status_code=404, detail="Reel poster not found.")
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/reels/video/{job_id}")
    def reels_video(job_id: str) -> FileResponse:
        path = _reel_video_file(app.state.reels, job_id)
        return FileResponse(
            path,
            media_type="video/mp4",
            filename=f"reel-{job_id}.mp4",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/reels/download/{job_id}")
    def reels_download(job_id: str) -> FileResponse:
        path = _reel_video_file(app.state.reels, job_id)
        filename = f"reel-{job_id}.mp4"
        return FileResponse(
            path,
            media_type="video/mp4",
            filename=filename,
            content_disposition_type="attachment",
            headers={
                "Cache-Control": "no-store",
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Content-Type": "video/mp4",
            },
        )

    @app.post("/api/reels/save/{job_id}")
    def reels_save(job_id: str) -> dict[str, Any]:
        try:
            saved = app.state.reels.save_to_downloads(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid identifier.") from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Reel video not found.") from exc
        return {"ok": True, **saved}

    @app.post("/api/reels/open-folder/{job_id}")
    async def reels_open_folder(
        job_id: str,
        request: Request,
        path: str | None = Query(default=None),
    ) -> dict[str, Any]:
        requested = path
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001 - empty body opens the job video
            body = {}
        if isinstance(body, dict) and body.get("path"):
            requested = requested or str(body.get("path"))
        try:
            result = app.state.reels.open_saved_folder(job_id, requested)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return result

    @app.get("/api/agent")
    def agent_snapshot() -> dict[str, Any]:
        payload = app.state.runtime.snapshot()
        payload["ok"] = True
        payload["notifications"] = app.state.runtime.scheduler.notifications(limit=20)
        return payload

    @app.get("/api/memory")
    def memory_list(q: str | None = None, limit: int = 50) -> dict[str, Any]:
        store = app.state.runtime.memory
        rows = store.search(q, limit=limit) if q else store.list(limit=limit)
        return {"ok": True, "items": [item.to_dict() for item in rows], "count": store.count()}

    @app.post("/api/memory")
    def memory_add(payload: MemoryWriteRequest) -> dict[str, Any]:
        record = app.state.runtime.memory.add(
            payload.content, kind=payload.kind, tags=payload.tags, source="dashboard"
        )
        return {"ok": True, "item": record.to_dict()}

    @app.delete("/api/memory/{memory_id}")
    def memory_delete(memory_id: str) -> dict[str, Any]:
        removed = app.state.runtime.memory.delete(memory_id)
        if not removed:
            raise HTTPException(status_code=404, detail="Memory not found.")
        return {"ok": True, "id": memory_id}

    @app.get("/api/skills")
    def skills_list() -> dict[str, Any]:
        return {"ok": True, "items": [item.to_dict() for item in app.state.runtime.skills.list()]}

    @app.get("/api/jobs")
    def jobs_list() -> dict[str, Any]:
        return {"ok": True, "items": [item.to_dict() for item in app.state.runtime.scheduler.list()]}

    @app.post("/api/jobs")
    def jobs_add(payload: ScheduleRequest) -> dict[str, Any]:
        try:
            job = app.state.runtime.scheduler.add_from_text(payload.request)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "job": job.to_dict()}

    @app.post("/api/jobs/tick")
    def jobs_tick() -> dict[str, Any]:
        return {"ok": True, "events": app.state.runtime.scheduler.tick()}

    @app.delete("/api/jobs/{job_id}")
    def jobs_delete(job_id: str) -> dict[str, Any]:
        removed = app.state.runtime.scheduler.delete(job_id)
        if not removed:
            raise HTTPException(status_code=404, detail="Job not found.")
        return {"ok": True, "id": job_id}

    @app.get("/api/subagents")
    def subagents_list() -> dict[str, Any]:
        return {"ok": True, "items": [item.to_dict() for item in app.state.runtime.subagents.list()]}

    @app.post("/api/subagents")
    def subagents_spawn(payload: SubagentSpawnRequest) -> dict[str, Any]:
        record = app.state.runtime.subagents.spawn(payload.task, backend=payload.backend)
        return {"ok": True, "subagent": record.to_dict()}

    @app.get("/api/subagents/{subagent_id}")
    def subagents_inspect(subagent_id: str) -> dict[str, Any]:
        try:
            return app.state.runtime.subagents.inspect(subagent_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/subagents/{subagent_id}/script")
    def subagents_script(subagent_id: str, payload: SubagentScriptRequest) -> dict[str, Any]:
        try:
            return app.state.runtime.subagents.run_script(
                subagent_id, payload.filename, args=payload.args, source=payload.source
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (RuntimeError, FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/subagents/{subagent_id}/stop")
    def subagents_stop(subagent_id: str) -> dict[str, Any]:
        try:
            record = app.state.runtime.subagents.stop(subagent_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"ok": True, "subagent": record.to_dict()}

    @app.post("/api/subagents/{subagent_id}/resume")
    def subagents_resume(subagent_id: str) -> dict[str, Any]:
        try:
            record = app.state.runtime.subagents.resume(subagent_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"ok": True, "subagent": record.to_dict()}

    @app.get("/api/sandbox/backends")
    def sandbox_backends() -> dict[str, Any]:
        return {"ok": True, "items": app.state.runtime.sandbox.backends()}

    @app.post("/api/sandbox/run")
    def sandbox_run(payload: SandboxRunRequest) -> dict[str, Any]:
        result = app.state.runtime.sandbox.run(
            payload.command,
            backend=payload.backend,
            limits=SandboxLimits(timeout_seconds=payload.timeout_seconds),
        )
        body = result.to_dict()
        body["ok"] = result.ok
        return body

    @app.post("/api/backup")
    def backup_create() -> dict[str, Any]:
        return create_backup(app.state.runtime.data_dir)

    @app.post("/api/restore")
    def backup_restore(payload: BackupRestoreRequest) -> dict[str, Any]:
        target = Path(payload.data_dir) if payload.data_dir else app.state.runtime.data_dir
        try:
            return restore_backup(Path(payload.path), target)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/connectors/message")
    def connector_message(payload: ConnectorMessageRequest) -> dict[str, Any]:
        if payload.connector == "dashboard":
            text = app.state.dashboard.receive(payload.text, chat_id=payload.chat_id)
        else:
            from local_agent.connectors.base import InboundMessage

            reply = app.state.gateway.handle(
                InboundMessage(connector=payload.connector, chat_id=payload.chat_id, text=payload.text)
            )
            text = reply.text
        return {"ok": True, "output": text, "connector": payload.connector, "chat_id": payload.chat_id}

    @app.get("/api/connectors")
    def connectors_status() -> dict[str, Any]:
        return {
            "ok": True,
            "identity": app.state.runtime.identity.to_dict(),
            "connectors": [
                {"name": "cli", "configured": True, "available": True},
                {"name": "dashboard", "configured": True, "available": True},
                *app.state.runtime.connector_statuses(),
            ],
        }

    @app.post("/api/connectors/whatsapp/webhook")
    async def whatsapp_webhook(request: Request) -> dict[str, Any]:
        hub = getattr(app.state.runtime, "_hub", None)
        connector = hub.whatsapp if hub is not None else None
        if connector is None:
            from local_agent.connectors.whatsapp import WhatsAppConnector

            connector = WhatsAppConnector()
            connector.gateway = app.state.gateway
        try:
            payload = await request.json()
        except Exception as exc:  # noqa: BLE001 - webhook bodies must be JSON
            raise HTTPException(status_code=400, detail="WhatsApp webhook body must be JSON.") from exc
        inbound = connector.handle_webhook(payload if isinstance(payload, dict) else {})
        return {"ok": True, "handled": len(inbound)}

    @app.get("/api/service")
    def service_get() -> dict[str, Any]:
        from local_agent.service import service_status

        return service_status()

    @app.post("/api/service/install")
    def service_install() -> dict[str, Any]:
        from local_agent.service import install_service

        return install_service()

    @app.post("/api/service/uninstall")
    def service_uninstall() -> dict[str, Any]:
        from local_agent.service import uninstall_service

        return uninstall_service()

    @app.delete("/api/reels/jobs/{job_id}")
    def reels_delete(job_id: str) -> dict[str, Any]:
        try:
            removed = app.state.reels.delete(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid identifier.") from exc
        if not removed:
            raise HTTPException(status_code=404, detail="Reel job not found.")
        return {"ok": True, "job_id": job_id}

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
        live_mailbox=settings.live_mailbox,
        context_window=settings.context_window,
        compact_at_tokens=settings.compact_at_tokens,
        data_dir=settings.data_dir,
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
    context_window = resolve_context_window(payload.context_window or settings.context_window)
    compact_at = payload.compact_at_tokens or settings.compact_at_tokens or default_compact_at(context_window)
    model: ChatModel = (
        MockLLM(step_delay=mock_delay)
        if payload.mock
        else LocalLLM(settings, context_window=context_window)
    )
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

    if payload.mock:
        async with MCPClientManager(settings) as runtime:
            agent = Agent(
                model,
                runtime,
                prompt_version=settings.prompt_version,
                max_steps=settings.max_steps,
                dry_run=payload.dry_run,
                confirm=None,
                tracer=sink,
                context_window=context_window,
                compact_at_tokens=compact_at,
            )
            result = await agent.run(prompt, history=payload.history)
    else:
        result = await run_live_turn(
            settings,
            prompt,
            history=payload.history,
            dry_run=payload.dry_run,
            tracer=sink,
            model=model,
            context_window=context_window,
            compact_at_tokens=compact_at,
            connector="dashboard",
            chat_id="ui",
        )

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
        "context_usage": result.context_usage,
        "compacted": result.compacted,
        "context_window": payload.context_window,
        "compact_at_tokens": payload.compact_at_tokens,
    }


def _unique_trace_path(traces_dir: Path) -> Path:
    traces_dir.mkdir(parents=True, exist_ok=True)
    return traces_dir / f"run_{timestamp_slug()}_{uuid.uuid4().hex[:8]}.jsonl"


def _workspace_sections(
    files: list[dict[str, Any]],
    images: list[dict[str, Any]],
    reels: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    chat_files = [
        item
        for item in files
        if item.get("type") == "file" and not str(item.get("path") or "").startswith("reels/")
    ]
    image_files = [
        {
            "path": item.get("filename") or item.get("id"),
            "type": "image",
            "url": item.get("url"),
            "filename": item.get("filename"),
        }
        for item in images
        if not str(item.get("filename") or "").startswith("source_")
    ]
    reel_files = [
        {
            "path": f"reels/{item.get('job_id')}/reel.mp4",
            "type": "reel",
            "job_id": item.get("job_id"),
            "url": item.get("video_url"),
            "status": item.get("status"),
            "duration_seconds": item.get("duration_seconds"),
            "created_at": item.get("created_at"),
        }
        for item in reels
        if item.get("job_id")
    ]
    return {"chat": chat_files, "image": image_files, "reels": reel_files}


def _clear_chat_workspace(root: Path) -> int:
    removed = 0
    root_resolved = root.resolve()
    for path in sorted(root_resolved.rglob("*"), reverse=True):
        try:
            relative = path.resolve().relative_to(root_resolved)
        except ValueError:
            continue
        if relative.parts and relative.parts[0] == "reels":
            continue
        if any(part.startswith(".") for part in relative.parts):
            continue
        if path.is_file():
            path.unlink(missing_ok=True)
            removed += 1
        elif path.is_dir():
            try:
                path.rmdir()
            except OSError:
                continue
    ensure_workspace(root_resolved)
    tasks_md = root_resolved / "TASKS.md"
    if tasks_md.is_file():
        tasks_md.unlink(missing_ok=True)
    return removed


def _clear_generated_images(images_dir: Path) -> int:
    removed = 0
    if not images_dir.is_dir():
        return 0
    for path in images_dir.iterdir():
        if path.is_file():
            path.unlink(missing_ok=True)
            removed += 1
    return removed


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


def _reel_video_file(manager: ReelJobManager, job_id: str) -> Path:
    try:
        path = manager.video_path(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid identifier.") from exc
    if path is None:
        raise HTTPException(status_code=404, detail="Reel video not found.")
    return path


def _safe_image_file(directory: Path, filename: str) -> Path:
    if not filename or not SAFE_ID.fullmatch(filename) or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid identifier.")
    suffix = Path(filename).suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
        raise HTTPException(status_code=400, detail="Invalid identifier.")
    directory_resolved = directory.resolve()
    candidate = (directory_resolved / filename).resolve()
    try:
        candidate.relative_to(directory_resolved)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid identifier.") from exc
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="Not found.")
    return candidate


def _decode_data_url(data_url: str) -> tuple[bytes, str]:
    raw = (data_url or "").strip()
    if not raw:
        raise ValueError("Image data is required.")
    content_type = "image/png"
    encoded = raw
    if raw.startswith("data:"):
        header, _, encoded = raw.partition(",")
        if not encoded:
            raise ValueError("Image data URL is missing payload.")
        mime = header[5:].split(";")[0].strip()
        if mime:
            content_type = mime
    try:
        image_bytes = base64.b64decode(encoded, validate=False)
    except Exception as exc:  # noqa: BLE001
        raise ValueError("Image data is not valid base64.") from exc
    if not image_bytes:
        raise ValueError("Image data is empty.")
    return image_bytes, content_type


def _family_for_model(catalog: dict[str, Any], model: str) -> str:
    for group in ("checkpoints", "diffusion_models"):
        for item in catalog.get(group) or []:
            if isinstance(item, dict) and item.get("name") == model:
                return str(item.get("family") or "Model")
            if item == model:
                return "Model"
    return infer_family(model)


def _enhance_image_prompt(settings: Settings, payload: ComfyEnhanceRequest) -> str:
    instruction = (
        "Rewrite the user's image-edit instruction as a crisp, vivid prompt for an image model. "
        "Keep the requested change, mention the important visual details, and return only the prompt."
        if payload.editing
        else "Expand the user's short idea into a crisp, vivid image-generation prompt. "
        "Include subject, setting, lighting, style, and composition. Return only the prompt."
    )
    llm = LocalLLM(settings)
    response = llm.complete(
        [
            {"role": "system", "content": instruction},
            {"role": "user", "content": payload.prompt.strip()},
        ]
    )
    text = (response.content or "").strip().strip('"')
    if not text:
        raise RuntimeError("The local LLM returned an empty prompt.")
    return text


def _oauth_result_page(ok: bool, message: str) -> str:
    title = "Connected!" if ok else "Could not connect"
    color = "#0f766e" if ok else "#be123c"
    safe = (
        message.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>
body {{ font-family: Segoe UI, sans-serif; background:#0c1015; color:#e8eef5; display:grid; place-items:center; min-height:100vh; margin:0; }}
.card {{ background:#141a22; border:1px solid #2a3544; border-radius:16px; padding:28px 32px; max-width:32rem; }}
h1 {{ margin:0 0 8px; color:{color}; }}
p {{ margin:0; line-height:1.5; }}
</style></head>
<body><div class="card"><h1>{title}</h1><p>{safe}</p></div></body></html>"""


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
