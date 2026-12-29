"""Background reel generation pipeline and job manager."""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from local_agent.comfyui import probe_comfyui, scan_comfy_assets
from local_agent.config import Settings
from local_agent.llm import probe_server
from local_agent.reels.models import ReelCapabilities, ReelJobStatus, ReelPlan, ReelRequest
from local_agent.reels.music import resolve_music_track
from local_agent.reels.planner import plan_reel
from local_agent.reels.renderer import (
    FFMPEG_MISSING,
    RenderError,
    ffmpeg_available,
    find_ffmpeg,
    render_reel,
)
from local_agent.reels.tts import (
    CREATE_NO_WINDOW,
    select_tts_engine,
    synthesize_plan,
    tts_capabilities,
)
from local_agent.reels.visuals import render_plan_frames, select_visual_engine, visual_capabilities

SAFE_JOB_ID = re.compile(r"^[A-Za-z0-9._-]+$")


class ReelPipeline:
    """Run planning, TTS, visuals, music, and FFmpeg compositing for one request."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def plan(self, request: ReelRequest) -> ReelPlan:
        current = _settings_for_request(self.settings, request)
        return plan_reel(request, current)

    def generate(
        self,
        request: ReelRequest,
        job_dir: Path,
        *,
        on_progress: Any | None = None,
    ) -> tuple[ReelPlan, Path, dict[str, str]]:
        def emit(status: str, progress: int, message: str, **extra: Any) -> None:
            if on_progress:
                on_progress(status, progress, message, extra)

        emit("planning", 15, "Structuring script and hook")
        plan = self.plan(request)
        _write_json(job_dir / "plan.json", plan.model_dump())

        emit("voiceover", 35, "Generating voiceover")
        engine = select_tts_engine(request.voice)
        plan, voice_path, tts_used, tts_note = synthesize_plan(
            plan,
            job_dir / "audio",
            voice=request.voice,
            engine=engine,
        )
        _write_json(job_dir / "plan.json", plan.model_dump())

        references = materialize_reel_references(request, job_dir / "references", self.settings.workspace)
        emit("visuals", 55, "Creating 9:16 visuals")
        visual = select_visual_engine(
            request.visual_engine,
            comfyui_url=request.comfyui_url,
            comfyui_model=request.comfyui_model,
            loras=[item.model_dump() for item in request.comfyui_loras],
            denoise=request.visual_denoise,
            style=request.visual_style,
            references=references,
            clip=request.comfyui_clip,
            vae=request.comfyui_vae,
        )

        def on_visual(index: int, total: int, segment) -> None:
            span = 16
            progress = 55 + int(span * (index - 1) / max(1, total))
            engine_label = "ComfyUI" if visual.id == "comfyui" else "kinetic"
            emit("visuals", progress, f"{engine_label} scene {index}/{total}: {segment.text[:72]}")

        frames, visual_used, visual_warnings = render_plan_frames(
            plan,
            job_dir / "frames",
            visual,
            on_progress=on_visual,
        )

        emit("music", 72, "Mixing background music")
        music_path = resolve_music_track(
            request.music_mood,
            float(request.duration_seconds),
            job_dir / "audio" / "music.wav",
            workspace=self.settings.workspace,
        )

        emit("rendering", 85, "Rendering .mp4")
        if not ffmpeg_available():
            raise RenderError(FFMPEG_MISSING)
        output = job_dir / "reel.mp4"
        render_reel(
            plan,
            frame_paths=frames,
            voice_path=voice_path,
            music_path=music_path,
            work_dir=job_dir / "render",
            output_path=output,
        )
        notes = [item for item in (tts_note, *visual_warnings) if item]
        meta = {
            "visual_engine_used": visual_used,
            "tts_engine_used": tts_used,
            "note": " ".join(notes),
        }
        emit("done", 100, "Reel ready", **meta)
        return plan, output, meta


class ReelJobManager:
    """Keep reel jobs in memory and persist finished work under the workspace."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.pipeline = ReelPipeline(settings)
        self._jobs: dict[str, ReelJobStatus] = {}
        self._lock = threading.Lock()
        self.root = settings.workspace / "reels"
        self.root.mkdir(parents=True, exist_ok=True)
        self._load_history()

    def capabilities(self) -> ReelCapabilities:
        tts_engines, voices, tts_note = tts_capabilities()
        ffmpeg_path = find_ffmpeg()
        llm_available = False
        llm_models: list[str] = []
        try:
            probe = probe_server(self.settings)
            llm_available = bool(probe.get("ok"))
            llm_models = [str(name) for name in (probe.get("models") or []) if name]
        except Exception:  # noqa: BLE001 - capabilities still render if the LLM probe fails
            llm_available = False
            llm_models = []
        catalog: dict[str, Any] = {}
        try:
            catalog = scan_comfy_assets()
        except Exception:  # noqa: BLE001 - disk scan still helps if live probe fails
            try:
                catalog = probe_comfyui()
            except Exception:  # noqa: BLE001
                catalog = {}
        return ReelCapabilities(
            ffmpeg_available=bool(ffmpeg_path),
            ffmpeg_path=ffmpeg_path,
            tts_engines=tts_engines,
            visual_engines=visual_capabilities(),
            llm_available=llm_available,
            llm_models=llm_models,
            voices=voices,
            ffmpeg_hint=None if ffmpeg_path else FFMPEG_MISSING,
            tts_note=tts_note,
            comfyui={
                "connected": bool(catalog.get("connected")),
                "checkpoints": catalog.get("checkpoints") or [],
                "diffusion_models": catalog.get("diffusion_models") or [],
                "loras": catalog.get("loras") or [],
                "vaes": catalog.get("vaes") or [],
                "controlnets": catalog.get("controlnets") or [],
                "upscalers": catalog.get("upscalers") or [],
                "text_encoders": catalog.get("text_encoders") or catalog.get("clips") or [],
            },
        )

    def plan(self, request: ReelRequest) -> ReelPlan:
        return self.pipeline.plan(request)

    def start(self, request: ReelRequest) -> ReelJobStatus:
        job_id = uuid.uuid4().hex[:12]
        status = ReelJobStatus(
            job_id=job_id,
            status="queued",
            progress=0,
            stage_message="Queued",
            created_at=_now(),
            duration_seconds=request.duration_seconds,
            tone=request.tone,
            music_mood=request.music_mood,
        )
        job_dir = self.job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._jobs[job_id] = status
        self._persist(status)
        thread = threading.Thread(
            target=self._run_job,
            args=(job_id, request),
            name=f"reel-{job_id}",
            daemon=True,
        )
        thread.start()
        return status

    def get(self, job_id: str) -> ReelJobStatus | None:
        with self._lock:
            current = self._jobs.get(job_id)
        if current is not None:
            return current
        path = self.job_dir(job_id) / "job.json"
        if path.is_file():
            loaded = ReelJobStatus.model_validate_json(path.read_text(encoding="utf-8"))
            with self._lock:
                self._jobs[job_id] = loaded
            return loaded
        return None

    def history(self, limit: int = 24) -> list[ReelJobStatus]:
        self._load_history()
        with self._lock:
            rows = list(self._jobs.values())
        rows.sort(key=lambda item: item.created_at, reverse=True)
        return rows[:limit]

    def delete(self, job_id: str) -> bool:
        job_dir = self.job_dir(job_id)
        existed = job_dir.exists()
        if existed:
            shutil.rmtree(job_dir, ignore_errors=True)
        with self._lock:
            self._jobs.pop(job_id, None)
        return existed

    def clear_all(self) -> int:
        """Delete every generated reel job and uploaded reference screenshot."""
        removed = 0
        if self.root.is_dir():
            for path in list(self.root.iterdir()):
                if path.name == "music":
                    continue
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                    removed += 1
                elif path.is_file():
                    path.unlink(missing_ok=True)
                    removed += 1
        references = self.root / "references"
        references.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._jobs.clear()
        return removed

    def video_path(self, job_id: str) -> Path | None:
        path = self.job_dir(job_id) / "reel.mp4"
        return path if path.is_file() else None

    def frame_path(self, job_id: str, index: int) -> Path | None:
        if index < 0:
            return None
        frames_dir = (self.job_dir(job_id) / "frames").resolve()
        candidate = (frames_dir / f"frame_{index:02d}.png").resolve()
        try:
            candidate.relative_to(frames_dir)
        except ValueError:
            return None
        return candidate if candidate.is_file() else None

    def poster_path(self, job_id: str) -> Path | None:
        first = self.frame_path(job_id, 0)
        if first is not None:
            return first
        frames_dir = self.job_dir(job_id) / "frames"
        if not frames_dir.is_dir():
            return None
        matches = sorted(frames_dir.glob("frame_*.png"))
        return matches[0] if matches else None

    def save_to_downloads(self, job_id: str) -> dict[str, Any]:
        source = self.video_path(job_id)
        if source is None:
            raise FileNotFoundError("Reel video not found.")
        destination_dir = downloads_dir()
        destination = unique_download_path(destination_dir)
        shutil.copy2(source, destination)
        return {
            "saved_path": str(destination),
            "filename": destination.name,
            "size_bytes": destination.stat().st_size,
        }

    def open_saved_folder(self, job_id: str, path: str | None = None) -> dict[str, Any]:
        target = resolve_open_path(self, job_id, path)
        open_in_file_manager(target)
        return {"ok": True, "path": str(target)}

    def job_dir(self, job_id: str) -> Path:
        if not job_id or not SAFE_JOB_ID.fullmatch(job_id) or ".." in job_id:
            raise ValueError("Invalid job id.")
        root = self.root.resolve()
        candidate = (root / job_id).resolve()
        candidate.relative_to(root)
        return candidate

    def _run_job(self, job_id: str, request: ReelRequest) -> None:
        job_dir = self.job_dir(job_id)

        def on_progress(status: str, progress: int, message: str, extra: dict[str, Any]) -> None:
            self._update(
                job_id,
                status=status,  # type: ignore[arg-type]
                progress=progress,
                stage_message=message,
                visual_engine_used=str(extra.get("visual_engine_used") or ""),
                tts_engine_used=str(extra.get("tts_engine_used") or ""),
                note=str(extra.get("note") or "") or None,
            )

        try:
            plan, output, meta = self.pipeline.generate(request, job_dir, on_progress=on_progress)
            size = output.stat().st_size if output.is_file() else None
            self._update(
                job_id,
                status="done",
                progress=100,
                stage_message="Reel ready",
                plan=plan,
                visual_engine_used=meta.get("visual_engine_used") or "",
                tts_engine_used=meta.get("tts_engine_used") or "",
                note=meta.get("note") or None,
                video_url=f"/api/reels/video/{job_id}",
                download_url=f"/api/reels/download/{job_id}",
                file_size_bytes=size,
                error=None,
            )
        except Exception as exc:  # noqa: BLE001 - surface pipeline failures to the UI
            self._update(
                job_id,
                status="error",
                progress=100,
                stage_message="Generation failed",
                error=str(exc),
            )

    def _update(self, job_id: str, **changes: Any) -> None:
        with self._lock:
            current = self._jobs.get(job_id)
            if current is None:
                return
            payload = current.model_dump()
            for key, value in changes.items():
                if value == "" and key in {"visual_engine_used", "tts_engine_used"}:
                    continue
                payload[key] = value
            updated = ReelJobStatus.model_validate(payload)
            self._jobs[job_id] = updated
        self._persist(updated)

    def _persist(self, status: ReelJobStatus) -> None:
        path = self.job_dir(status.job_id) / "job.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(status.model_dump_json(indent=2), encoding="utf-8")

    def _load_history(self) -> None:
        if not self.root.is_dir():
            return
        for folder in self.root.iterdir():
            meta = folder / "job.json"
            if not folder.is_dir() or not meta.is_file():
                continue
            try:
                status = ReelJobStatus.model_validate_json(meta.read_text(encoding="utf-8"))
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            with self._lock:
                self._jobs.setdefault(status.job_id, status)


def settings_for_reel_llm(
    settings: Settings,
    *,
    llm_model: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> Settings:
    chosen = (llm_model or "auto").strip()
    selected_model = model
    if chosen and chosen.lower() not in {"auto", "off", "none", "disabled"}:
        selected_model = chosen
    if not any([provider, selected_model, base_url]):
        return settings
    from local_agent.config import load_settings

    return load_settings(
        provider=provider or settings.provider,
        model=selected_model or settings.model,
        base_url=base_url or settings.base_url,
        workspace=settings.workspace,
        max_steps=settings.max_steps,
        mcp_config=settings.mcp_config,
        prompt_version=settings.prompt_version,
        runs_dir=settings.runs_dir,
        api_key=settings.api_key,
        live_mailbox=settings.live_mailbox,
        context_window=settings.context_window,
        compact_at_tokens=settings.compact_at_tokens,
    )


def _settings_for_request(settings: Settings, request: ReelRequest) -> Settings:
    return settings_for_reel_llm(
        settings,
        llm_model=request.llm_model,
        provider=request.provider,
        model=request.model,
        base_url=request.base_url,
    )


SAFE_REFERENCE_ID = re.compile(r"^[A-Za-z0-9._-]+$")


def references_dir(workspace: Path) -> Path:
    path = workspace / "reels" / "references"
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_reel_reference(workspace: Path, filename: str, image_bytes: bytes) -> dict[str, str]:
    suffix = Path(filename or "screenshot.png").suffix.lower() or ".png"
    if suffix not in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
        suffix = ".png"
    ref_id = uuid.uuid4().hex[:12]
    stored = f"{ref_id}{suffix}"
    destination = references_dir(workspace) / stored
    destination.write_bytes(image_bytes)
    return {
        "id": stored,
        "filename": stored,
        "url": f"/api/reels/references/{stored}",
    }


def resolve_reel_reference(workspace: Path, ref_id: str) -> Path:
    if not ref_id or not SAFE_REFERENCE_ID.fullmatch(ref_id) or ".." in ref_id:
        raise ValueError("Invalid reference image id.")
    root = references_dir(workspace).resolve()
    candidate = (root / ref_id).resolve()
    candidate.relative_to(root)
    if not candidate.is_file():
        raise FileNotFoundError("Reference screenshot not found.")
    return candidate


def materialize_reel_references(request: ReelRequest, dest_dir: Path, workspace: Path) -> list[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for ref_id in request.reference_ids:
        source = resolve_reel_reference(workspace, ref_id)
        target = dest_dir / source.name
        shutil.copy2(source, target)
        paths.append(target)
    for index, item in enumerate(request.reference_images):
        raw = item.data_url
        encoded = raw.partition(",")[2] if raw.startswith("data:") else raw
        image_bytes = base64.b64decode(encoded, validate=False)
        if not image_bytes:
            raise ValueError("Reference screenshot data is empty.")
        suffix = Path(item.filename or "screenshot.png").suffix.lower() or ".png"
        if suffix not in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
            suffix = ".png"
        target = dest_dir / f"inline_{index:02d}{suffix}"
        target.write_bytes(image_bytes)
        paths.append(target)
    return paths


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def downloads_dir() -> Path:
    override = (os.environ.get("LOCAL_AGENT_DOWNLOADS_DIR") or "").strip()
    path = Path(override).expanduser() if override else Path.home() / "Downloads"
    path.mkdir(parents=True, exist_ok=True)
    return path


def unique_download_path(directory: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    candidate = directory / f"reel-{stamp}.mp4"
    index = 2
    while candidate.exists():
        candidate = directory / f"reel-{stamp}-{index}.mp4"
        index += 1
    return candidate


def resolve_open_path(manager: ReelJobManager, job_id: str, raw_path: str | None) -> Path:
    allowed = [manager.root.resolve(), downloads_dir().resolve()]
    if raw_path:
        candidate = Path(raw_path).expanduser().resolve()
    else:
        video = manager.video_path(job_id)
        if video is None:
            raise FileNotFoundError("Reel video not found.")
        candidate = video.resolve()
    if not candidate.exists():
        raise FileNotFoundError("That file is no longer on disk.")
    for root in allowed:
        try:
            candidate.relative_to(root)
            return candidate
        except ValueError:
            continue
    raise ValueError("Path is outside the reels workspace and Downloads folder.")


def open_in_file_manager(path: Path) -> None:
    resolved = path.resolve()
    kwargs: dict[str, Any] = {"check": False}
    if sys.platform == "win32":
        kwargs["creationflags"] = CREATE_NO_WINDOW
        subprocess.Popen(["explorer", f"/select,{resolved}"], **kwargs)
        return
    if sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(resolved)], **kwargs)
        return
    folder = resolved if resolved.is_dir() else resolved.parent
    subprocess.Popen(["xdg-open", str(folder)], **kwargs)
