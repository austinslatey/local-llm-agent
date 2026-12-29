"""Expose existing ComfyUI image generation as an agent tool."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from local_agent.comfyui import (
    ComfyUIError,
    build_workflow,
    probe_comfyui,
    resolve_comfyui_url,
    run_workflow,
)


def generate_image(prompt: str, output_dir: Path, *, base_url: str | None = None) -> dict[str, Any]:
    text = (prompt or "").strip()
    if not text:
        raise ValueError("Image prompt must not be empty.")
    status = probe_comfyui(base_url)
    if not status.get("connected"):
        return {
            "ok": False,
            "error": status.get("hint") or status.get("error") or "ComfyUI is offline.",
        }
    resolved = resolve_comfyui_url(base_url)
    checkpoints = status.get("checkpoints") or status.get("diffusion_models") or []
    model = str(checkpoints[0]) if checkpoints else ""
    if not model:
        return {"ok": False, "error": "ComfyUI is connected but no checkpoint or diffusion model is installed."}
    model_type = "checkpoint" if status.get("checkpoints") else "diffusion"
    try:
        workflow = build_workflow(prompt=text, model=model, model_type=model_type)
        result = run_workflow(resolved, workflow, output_dir, metadata={"prompt": text, "source": "agent-tool"})
    except (ComfyUIError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": True, "engine": "comfyui", "result": result}
