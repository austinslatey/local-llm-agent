"""ComfyUI HTTP client, catalog discovery, and workflow builder."""

from __future__ import annotations

import contextlib
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from local_agent.config import user_data_dir
from local_agent.tracing import timestamp_slug, utc_now

DEFAULT_COMFYUI_URL = "http://127.0.0.1:8188"
OFFLINE_HINT = "Start ComfyUI on http://127.0.0.1:8188 or enter your ComfyUI URL above"
PROBE_TIMEOUT = httpx.Timeout(3.0)
CREATE_NO_WINDOW = 0x08000000
LOG_LINE_LIMIT = 80
LAUNCH_WAIT_SECONDS = 25.0
MODEL_EXTENSIONS = {".safetensors", ".ckpt", ".pt", ".pth", ".gguf", ".bin"}
ASSET_FOLDERS: dict[str, tuple[str, ...]] = {
    "checkpoints": ("checkpoints",),
    "diffusion_models": ("diffusion_models", "unet"),
    "loras": ("loras",),
    "vaes": ("vae",),
    "controlnets": ("controlnet",),
    "upscalers": ("upscale_models",),
    "text_encoders": ("clip", "text_encoders"),
}
EXTRA_PATH_KEYS = (
    "checkpoints",
    "diffusion_models",
    "unet",
    "loras",
    "vae",
    "controlnet",
    "upscale_models",
    "clip",
    "text_encoders",
    "embeddings",
    "clip_vision",
)
EXPECTED_FOLDER_HINTS = {
    "checkpoints": "models/checkpoints",
    "diffusion_models": "models/diffusion_models or models/unet",
    "loras": "models/loras",
    "vaes": "models/vae",
    "controlnets": "models/controlnet",
    "upscalers": "models/upscale_models",
    "text_encoders": "models/clip or models/text_encoders",
}
ASSET_LABELS = {
    "checkpoints": "checkpoints",
    "diffusion_models": "diffusion models",
    "loras": "LoRAs",
    "vaes": "VAEs",
    "controlnets": "ControlNets",
    "upscalers": "upscalers",
    "text_encoders": "CLIP / text encoders",
}
GENERATE_TIMEOUT = httpx.Timeout(connect=5.0, read=120.0, write=30.0, pool=5.0)
POLL_INTERVAL_SECONDS = 0.4
DEFAULT_POLL_TIMEOUT_SECONDS = 600.0
SAFE_FILENAME = re.compile(r"^[A-Za-z0-9._-]+$")

QUALITY_STEPS = {"draft": 12, "standard": 24, "high": 36}
ASPECT_SIZES = {
    "1:1": (1024, 1024),
    "3:4": (896, 1152),
    "4:3": (1152, 896),
    "16:9": (1344, 768),
    "9:16": (768, 1344),
}
SD15_ASPECT_SIZES = {
    "1:1": (512, 512),
    "3:4": (448, 576),
    "4:3": (576, 448),
    "16:9": (672, 384),
    "9:16": (576, 1024),
}
DEFAULT_SAMPLERS = ("euler", "dpmpp_2m")
DEFAULT_SCHEDULERS = ("normal", "karras")
PLACEHOLDERS = ("{{PROMPT}}", "{{NEGATIVE_PROMPT}}", "{{IMAGE}}", "{{SEED}}")


class ComfyUIError(RuntimeError):
    """Raised when ComfyUI is unreachable or a workflow fails."""


def resolve_comfyui_url(url: str | None = None) -> str:
    """Return a normalized ComfyUI base URL from the request, env, saved config, or default."""
    saved = ""
    try:
        saved = str(load_comfyui_config().get("comfyui_url") or "")
    except Exception:  # noqa: BLE001 - URL resolution must stay available during config errors
        saved = ""
    raw = (url or os.getenv("COMFYUI_BASE_URL") or saved or DEFAULT_COMFYUI_URL).strip().rstrip("/")
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("ComfyUI URL must be an http(s) address such as http://127.0.0.1:8188.")
    return raw


def infer_family(filename: str) -> str:
    """Guess a model family badge from a checkpoint or UNET filename."""
    name = filename.lower().replace("\\", "/")
    stem = Path(name).name
    if "z-image" in stem or "zimage" in stem or "z_image" in stem:
        return "Z-Image"
    if "qwen" in stem and "qwen_3_4b" not in stem and "qwen3_4b" not in stem and "qwen-3-4b" not in stem:
        return "Qwen Image"
    if "flux" in stem:
        return "Flux"
    if "pony" in stem:
        return "Pony"
    if any(token in stem for token in ("sdxl", "sd_xl", "sd-xl", ".xl.", "_xl_", "-xl-", "-xl.", "juggernaut")):
        return "SDXL"
    if any(token in stem for token in ("sd15", "sd1.5", "sd_1.5", "v1-5", "v1.5", "sd-1.5")):
        return "SD 1.5"
    return "Model"


def tagged_models(names: list[str]) -> list[dict[str, str]]:
    return [{"name": name, "family": infer_family(name)} for name in names]


def probe_comfyui(base_url: str | None = None) -> dict[str, Any]:
    """Discover installed ComfyUI models, LoRAs, samplers, and schedulers."""
    try:
        resolved = resolve_comfyui_url(base_url)
    except ValueError as exc:
        return _offline_status(base_url or DEFAULT_COMFYUI_URL, str(exc))

    result: dict[str, Any] = {
        "ok": False,
        "connected": False,
        "base_url": resolved,
        "checkpoints": [],
        "diffusion_models": [],
        "loras": [],
        "samplers": list(DEFAULT_SAMPLERS),
        "schedulers": list(DEFAULT_SCHEDULERS),
        "vaes": [],
        "clips": [],
        "controlnets": [],
        "upscalers": [],
        "text_encoders": [],
        "error": None,
        "hint": None,
    }
    try:
        with httpx.Client(timeout=PROBE_TIMEOUT) as client:
            reachable = _probe_reachable(client, resolved)
            if not reachable:
                return _offline_status(resolved, f"Could not connect to {resolved}")
            object_info = _fetch_object_info(client, resolved)
    except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError):
        return _offline_status(resolved, f"Could not connect to {resolved}")
    except Exception as exc:  # noqa: BLE001 - surface probe failures to the UI
        return _offline_status(resolved, str(exc))

    checkpoints = _combo_values(object_info, "CheckpointLoaderSimple", "ckpt_name")
    if not checkpoints:
        checkpoints = _combo_values(object_info, "CheckpointLoader", "ckpt_name")
    diffusion = _combo_values(object_info, "UNETLoader", "unet_name")
    loras = _combo_values(object_info, "LoraLoader", "lora_name")
    if not loras:
        loras = _combo_values(object_info, "LoraLoaderModelOnly", "lora_name")
    samplers = _combo_values(object_info, "KSampler", "sampler_name") or list(DEFAULT_SAMPLERS)
    schedulers = _combo_values(object_info, "KSampler", "scheduler") or list(DEFAULT_SCHEDULERS)
    vaes = _combo_values(object_info, "VAELoader", "vae_name")
    clips = _combo_values(object_info, "CLIPLoader", "clip_name")
    if not clips:
        clips = _combo_values(object_info, "DualCLIPLoader", "clip_name1")
    extra_clips = _combo_values(object_info, "DualCLIPLoader", "clip_name2")
    for name in extra_clips:
        if name not in clips:
            clips.append(name)
    controlnets = _combo_values(object_info, "ControlNetLoader", "control_net_name")
    upscalers = _combo_values(object_info, "UpscaleModelLoader", "model_name")

    result.update(
        {
            "ok": True,
            "connected": True,
            "checkpoints": tagged_models(checkpoints),
            "diffusion_models": tagged_models(diffusion),
            "loras": loras,
            "samplers": samplers,
            "schedulers": schedulers,
            "vaes": vaes,
            "clips": clips,
            "controlnets": controlnets,
            "upscalers": upscalers,
            "text_encoders": clips,
        }
    )
    if not checkpoints and not diffusion:
        result["hint"] = (
            "ComfyUI is reachable but reported no checkpoints or diffusion models. "
            "Install a model in ComfyUI, then refresh."
        )
    return result


def upload_image(
    base_url: str,
    filename: str,
    image_bytes: bytes,
    content_type: str = "image/png",
) -> dict[str, str]:
    """Upload an image to ComfyUI so LoadImage can read it."""
    resolved = resolve_comfyui_url(base_url)
    safe_name = _safe_upload_name(filename)
    try:
        with httpx.Client(timeout=GENERATE_TIMEOUT) as client:
            response = client.post(
                f"{resolved}/upload/image",
                files={"image": (safe_name, image_bytes, content_type or "application/octet-stream")},
                data={"type": "input", "overwrite": "true"},
            )
            response.raise_for_status()
            payload = response.json()
    except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError) as exc:
        raise ComfyUIError(OFFLINE_HINT) from exc
    except httpx.HTTPStatusError as exc:
        raise ComfyUIError(f"ComfyUI rejected the image upload ({exc.response.status_code}).") from exc
    except Exception as exc:  # noqa: BLE001
        raise ComfyUIError(str(exc)) from exc

    name = str(payload.get("name") or safe_name)
    subfolder = str(payload.get("subfolder") or "")
    image_type = str(payload.get("type") or "input")
    stored = f"{subfolder}/{name}" if subfolder else name
    return {"name": stored, "subfolder": subfolder, "type": image_type, "filename": name}


def build_workflow(
    *,
    prompt: str,
    negative_prompt: str = "",
    model: str,
    model_type: str = "checkpoint",
    loras: list[dict[str, Any]] | None = None,
    source_image: str | None = None,
    quality: str = "standard",
    aspect: str = "1:1",
    batch_size: int = 1,
    steps: int | None = None,
    cfg: float | None = None,
    denoise: float | None = None,
    sampler_name: str | None = None,
    scheduler: str | None = None,
    seed: int | None = None,
    custom_workflow_json: str | dict[str, Any] | None = None,
    vae: str | None = None,
    clip: str | None = None,
    clips: list[str] | None = None,
) -> dict[str, Any]:
    """Build a ComfyUI API workflow for txt2img, img2img, or a custom graph."""
    resolved_seed = _resolve_seed(seed)
    if custom_workflow_json:
        return substitute_workflow_placeholders(
            custom_workflow_json,
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=source_image or "",
            seed=resolved_seed,
        )

    family = infer_family(model)
    width, height = resolve_size(aspect, family=family, quality=quality)
    resolved_steps = int(steps) if steps is not None else _default_steps(model, family, quality)
    resolved_cfg = float(cfg) if cfg is not None else _default_cfg(family)
    editing = bool(source_image)
    resolved_denoise = _resolve_denoise(denoise, editing=editing)
    resolved_sampler = sampler_name or "euler"
    resolved_scheduler = scheduler or _default_scheduler(family)
    resolved_batch = max(1, min(4, int(batch_size or 1)))
    lora_list = [_normalize_lora(item) for item in (loras or []) if item and item.get("name")]

    workflow: dict[str, Any] = {}
    if model_type == "unet":
        model_ref, clip_ref, vae_ref = _add_unet_loaders(
            workflow,
            model=model,
            family=family,
            vae=vae,
            clip=clip,
            clips=clips or [],
        )
    else:
        workflow["1"] = {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": model},
        }
        model_ref, clip_ref, vae_ref = ["1", 0], ["1", 1], ["1", 2]

    model_ref, clip_ref = _chain_loras(workflow, lora_list, model_ref, clip_ref)
    model_ref = _maybe_apply_model_sampling(workflow, model_ref, family)

    workflow["2"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"text": prompt, "clip": clip_ref},
    }
    workflow["3"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"text": negative_prompt or "", "clip": clip_ref},
    }

    if editing:
        workflow["4"] = {
            "class_type": "LoadImage",
            "inputs": {"image": source_image},
        }
        workflow["12"] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["4", 0],
                "upscale_method": "lanczos",
                "width": width,
                "height": height,
                "crop": "center",
            },
        }
        workflow["5"] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["12", 0], "vae": vae_ref},
        }
        latent_ref: list[Any] = ["5", 0]
        if resolved_batch > 1:
            workflow["9"] = {
                "class_type": "RepeatLatentBatch",
                "inputs": {"samples": ["5", 0], "amount": resolved_batch},
            }
            latent_ref = ["9", 0]
    else:
        workflow["5"] = {
            "class_type": _empty_latent_node(family),
            "inputs": {"width": width, "height": height, "batch_size": resolved_batch},
        }
        latent_ref = ["5", 0]

    workflow["6"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": resolved_seed,
            "steps": resolved_steps,
            "cfg": resolved_cfg,
            "sampler_name": resolved_sampler,
            "scheduler": resolved_scheduler,
            "denoise": resolved_denoise,
            "model": model_ref,
            "positive": ["2", 0],
            "negative": ["3", 0],
            "latent_image": latent_ref,
        },
    }
    workflow["7"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["6", 0], "vae": vae_ref},
    }
    workflow["8"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["7", 0], "filename_prefix": "LocalLLMAgent"},
    }
    workflow["_meta"] = {
        "seed": resolved_seed,
        "steps": resolved_steps,
        "cfg": resolved_cfg,
        "denoise": resolved_denoise,
        "width": width,
        "height": height,
        "quality": quality,
        "aspect": aspect,
        "family": family,
        "editing": editing,
        "vae": vae,
        "clip": clip,
        "clips": list(clips or []),
        "clip_type": _clip_type(family) if model_type == "unet" else None,
    }
    return workflow


def substitute_workflow_placeholders(
    custom_workflow_json: str | dict[str, Any],
    *,
    prompt: str,
    negative_prompt: str,
    image: str,
    seed: int,
) -> dict[str, Any]:
    """Replace {{PROMPT}}, {{NEGATIVE_PROMPT}}, {{IMAGE}}, and {{SEED}} in a workflow."""
    if isinstance(custom_workflow_json, str):
        try:
            payload = json.loads(custom_workflow_json)
        except json.JSONDecodeError as exc:
            raise ValueError("Custom workflow JSON is invalid.") from exc
    else:
        payload = custom_workflow_json
    if not isinstance(payload, dict):
        raise ValueError("Custom workflow JSON must be an object.")
    replacements = {
        "{{PROMPT}}": prompt,
        "{{NEGATIVE_PROMPT}}": negative_prompt,
        "{{IMAGE}}": image,
        "{{SEED}}": str(seed),
    }
    substituted = _replace_placeholders(payload, replacements)
    if not isinstance(substituted, dict):
        raise ValueError("Custom workflow JSON must be an object.")
    substituted["_meta"] = {"seed": seed, "custom": True}
    return substituted


def run_workflow(
    base_url: str,
    workflow: dict[str, Any],
    output_dir: Path,
    *,
    metadata: dict[str, Any] | None = None,
    timeout_seconds: float = DEFAULT_POLL_TIMEOUT_SECONDS,
    poll_interval: float = POLL_INTERVAL_SECONDS,
) -> dict[str, Any]:
    """Queue a workflow, wait for outputs, and save images under output_dir."""
    resolved = resolve_comfyui_url(base_url)
    graph = {key: value for key, value in workflow.items() if not str(key).startswith("_")}
    client_id = uuid.uuid4().hex
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        with httpx.Client(timeout=GENERATE_TIMEOUT) as client:
            queued = client.post(
                f"{resolved}/prompt",
                json={"prompt": graph, "client_id": client_id},
            )
            queued.raise_for_status()
            queued_payload = queued.json()
            node_errors = queued_payload.get("node_errors") or {}
            if queued_payload.get("error") or node_errors:
                raise ComfyUIError(_format_queue_error(queued_payload))
            prompt_id = str(queued_payload.get("prompt_id") or "")
            if not prompt_id:
                raise ComfyUIError("ComfyUI did not return a prompt_id.")
            history_entry = _poll_history(
                client,
                resolved,
                prompt_id,
                timeout_seconds=timeout_seconds,
                poll_interval=poll_interval,
            )
            images = _collect_output_images(history_entry)
            if not images:
                raise ComfyUIError("ComfyUI finished without returning any images.")
            saved = _save_output_images(
                client,
                resolved,
                images,
                output_dir,
                metadata=metadata or {},
            )
    except ComfyUIError:
        raise
    except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError) as exc:
        raise ComfyUIError(OFFLINE_HINT) from exc
    except httpx.HTTPStatusError as exc:
        raise ComfyUIError(f"ComfyUI request failed ({exc.response.status_code}).") from exc
    except Exception as exc:  # noqa: BLE001
        raise ComfyUIError(str(exc)) from exc

    return {"prompt_id": prompt_id, "images": saved, "workflow": graph}


def list_saved_images(output_dir: Path) -> list[dict[str, Any]]:
    """Return saved generation records, newest first."""
    if not output_dir.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for path in output_dir.glob("*.png"):
        if not path.is_file() or not SAFE_FILENAME.fullmatch(path.name):
            continue
        meta_path = path.with_suffix(".json")
        metadata: dict[str, Any] = {}
        if meta_path.is_file():
            try:
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    metadata = loaded
            except (OSError, json.JSONDecodeError):
                metadata = {}
        records.append(
            {
                "id": path.stem,
                "filename": path.name,
                "url": f"/api/comfyui/images/{path.name}",
                "metadata": metadata,
                "mtime": path.stat().st_mtime,
            }
        )
    records.sort(key=lambda item: item.get("mtime") or 0, reverse=True)
    for item in records:
        item.pop("mtime", None)
    return records


def save_local_image(output_dir: Path, filename: str, image_bytes: bytes, *, prefix: str = "upload") -> str:
    """Write a local copy of an uploaded or generated image and return the filename."""
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(_safe_upload_name(filename)).suffix.lower() or ".png"
    if suffix not in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
        suffix = ".png"
    stored = f"{prefix}_{timestamp_slug()}_{uuid.uuid4().hex[:8]}{suffix}"
    (output_dir / stored).write_bytes(image_bytes)
    return stored


def resolve_size(aspect: str, *, family: str = "Model", quality: str = "standard") -> tuple[int, int]:
    """Return width and height for an aspect/quality preset."""
    key = aspect if aspect in ASPECT_SIZES else "1:1"
    if family == "SD 1.5":
        width, height = SD15_ASPECT_SIZES[key]
        if key == "1:1" and quality == "high":
            return 768, 768
        return width, height
    return ASPECT_SIZES[key]


def public_workflow(workflow: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in workflow.items() if not str(key).startswith("_")}


def _offline_status(base_url: str, error: str) -> dict[str, Any]:
    return {
        "ok": False,
        "connected": False,
        "base_url": base_url,
        "checkpoints": [],
        "diffusion_models": [],
        "loras": [],
        "samplers": list(DEFAULT_SAMPLERS),
        "schedulers": list(DEFAULT_SCHEDULERS),
        "vaes": [],
        "clips": [],
        "controlnets": [],
        "upscalers": [],
        "text_encoders": [],
        "error": error,
        "hint": OFFLINE_HINT,
    }


def _probe_reachable(client: httpx.Client, base_url: str) -> bool:
    for path in ("/system_stats", "/object_info"):
        try:
            response = client.get(f"{base_url}{path}")
            if response.status_code < 500:
                return True
        except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError):
            continue
    return False


def _fetch_object_info(client: httpx.Client, base_url: str) -> dict[str, Any]:
    response = client.get(f"{base_url}/object_info")
    if response.status_code < 400:
        payload = response.json()
        if isinstance(payload, dict) and payload:
            return payload
    merged: dict[str, Any] = {}
    for node in (
        "CheckpointLoaderSimple",
        "UNETLoader",
        "LoraLoader",
        "KSampler",
        "VAELoader",
        "CLIPLoader",
        "DualCLIPLoader",
        "LoraLoaderModelOnly",
        "CheckpointLoader",
        "ControlNetLoader",
        "UpscaleModelLoader",
    ):
        targeted = client.get(f"{base_url}/object_info/{node}")
        if targeted.status_code >= 400:
            continue
        payload = targeted.json()
        if isinstance(payload, dict):
            merged.update(payload)
    return merged


def _combo_values(object_info: dict[str, Any], node: str, field: str) -> list[str]:
    node_info = object_info.get(node)
    if not isinstance(node_info, dict):
        return []
    inputs = node_info.get("input") or {}
    spec = None
    for section in ("required", "optional"):
        block = inputs.get(section) or {}
        if isinstance(block, dict) and field in block:
            spec = block[field]
            break
    if spec is None:
        return []
    first = spec[0] if isinstance(spec, list) and spec else spec
    if isinstance(first, list):
        return [str(item) for item in first if item is not None and str(item)]
    if isinstance(first, dict):
        options = first.get("options") or first.get("values") or []
        if isinstance(options, list):
            return [str(item) for item in options if item is not None and str(item)]
    return []


def _safe_upload_name(filename: str) -> str:
    name = Path(filename or "upload.png").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "upload.png"
    if "." not in cleaned:
        cleaned = f"{cleaned}.png"
    return cleaned


def _resolve_seed(seed: int | None) -> int:
    if seed is None or int(seed) < 0:
        return random.randint(0, 2**32 - 1)
    return int(seed)


def _resolve_denoise(denoise: float | None, *, editing: bool) -> float:
    if denoise is None:
        return 0.65 if editing else 1.0
    return max(0.05, min(1.0, float(denoise)))


def _default_cfg(family: str) -> float:
    if family in {"Flux", "Z-Image", "Qwen Image"}:
        return 1.0
    return 7.0


def _default_steps(model: str, family: str, quality: str) -> int:
    if family == "Z-Image" and "turbo" in model.lower():
        return {"draft": 8, "standard": 9, "high": 12}.get(quality, 9)
    return QUALITY_STEPS.get(quality, 24)


def _default_scheduler(family: str) -> str:
    return "normal"


def _empty_latent_node(family: str) -> str:
    if family in {"Flux", "Z-Image", "Qwen Image"}:
        return "EmptySD3LatentImage"
    return "EmptyLatentImage"


def _maybe_apply_model_sampling(
    workflow: dict[str, Any],
    model_ref: list[Any],
    family: str,
) -> list[Any]:
    if family != "Z-Image":
        return model_ref
    workflow["13"] = {
        "class_type": "ModelSamplingAuraFlow",
        "inputs": {"model": model_ref, "shift": 3.0},
    }
    return ["13", 0]


def _normalize_lora(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": str(item.get("name")),
        "strength_model": float(item.get("strength_model", 0.8)),
        "strength_clip": float(item.get("strength_clip", 0.8)),
    }


def _chain_loras(
    workflow: dict[str, Any],
    loras: list[dict[str, Any]],
    model_ref: list[Any],
    clip_ref: list[Any],
) -> tuple[list[Any], list[Any]]:
    current_model = model_ref
    current_clip = clip_ref
    for index, lora in enumerate(loras):
        node_id = str(100 + index)
        workflow[node_id] = {
            "class_type": "LoraLoader",
            "inputs": {
                "model": current_model,
                "clip": current_clip,
                "lora_name": lora["name"],
                "strength_model": lora["strength_model"],
                "strength_clip": lora["strength_clip"],
            },
        }
        current_model = [node_id, 0]
        current_clip = [node_id, 1]
    return current_model, current_clip


def _add_unet_loaders(
    workflow: dict[str, Any],
    *,
    model: str,
    family: str,
    vae: str | None,
    clip: str | None,
    clips: list[str],
) -> tuple[list[Any], list[Any], list[Any]]:
    workflow["1"] = {
        "class_type": "UNETLoader",
        "inputs": {"unet_name": model, "weight_dtype": "default"},
    }
    clip_names = _unique_names(([clip] if clip else []) + list(clips))
    if family == "Flux":
        if len(clip_names) < 2:
            raise ValueError(_missing_clip_message(family))
        workflow["10"] = {
            "class_type": "DualCLIPLoader",
            "inputs": {
                "clip_name1": clip_names[0],
                "clip_name2": clip_names[1],
                "type": "flux",
            },
        }
    elif clip_names:
        workflow["10"] = {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_names[0], "type": _clip_type(family)},
        }
    else:
        raise ValueError(_missing_clip_message(family))
    vae_name = vae or _pick_vae_name([], family=family)
    if not vae_name:
        raise ValueError(_missing_vae_message(family))
    workflow["11"] = {
        "class_type": "VAELoader",
        "inputs": {"vae_name": vae_name},
    }
    return ["1", 0], ["10", 0], ["11", 0]


def pick_unet_assets(
    *,
    family: str,
    vaes: list[str],
    clips: list[str],
    vae: str | None = None,
    clip: str | None = None,
) -> tuple[str | None, str | None, list[str]]:
    """Choose CLIP/VAE filenames for a UNET workflow from the live catalog."""
    chosen_vae = vae or _pick_vae_name(vaes, family=family)
    chosen_clips = _pick_clip_names(family, clips, clip)
    chosen_clip = chosen_clips[0] if chosen_clips else None
    if not chosen_vae:
        raise ValueError(_missing_vae_message(family))
    if family == "Flux" and len(chosen_clips) < 2:
        raise ValueError(_missing_clip_message(family))
    if not chosen_clip:
        raise ValueError(_missing_clip_message(family))
    return chosen_vae, chosen_clip, chosen_clips


def describe_unet_pairing(
    *,
    family: str,
    vaes: list[str],
    clips: list[str],
    vae: str | None = None,
    clip: str | None = None,
) -> dict[str, Any]:
    """Return the auto-picked companions plus any pairing error for the UI."""
    try:
        chosen_vae, chosen_clip, chosen_clips = pick_unet_assets(
            family=family,
            vaes=vaes,
            clips=clips,
            vae=vae,
            clip=clip,
        )
        error = None
    except ValueError as exc:
        chosen_vae = vae or _pick_vae_name(vaes, family=family)
        chosen_clips = _pick_clip_names(family, clips, clip)
        chosen_clip = chosen_clips[0] if chosen_clips else clip
        error = str(exc)
    return {
        "family": family,
        "vae": chosen_vae,
        "clip": chosen_clip,
        "clips": chosen_clips,
        "clip_type": _clip_type(family),
        "vaes": vaes,
        "available_clips": clips,
        "error": error,
    }


def _asset_stem(name: str) -> str:
    return Path(str(name).replace("\\", "/")).name.lower()


def _unique_names(names: list[str]) -> list[str]:
    seen: list[str] = []
    for name in names:
        if name and name not in seen:
            seen.append(name)
    return seen


def _find_named(names: list[str], *needles: str) -> str | None:
    lowered = [(name, _asset_stem(name)) for name in names]
    for needle in needles:
        token = needle.lower()
        for name, low in lowered:
            if token in low:
                return name
    return None


def _pick_vae_name(vaes: list[str], family: str = "Model") -> str | None:
    if not vaes:
        return None
    if family in {"Flux", "Z-Image", "Qwen Image"}:
        exact = next((name for name in vaes if _asset_stem(name) in {"ae.safetensors", "ae.sft", "ae.pt"}), None)
        if exact:
            return exact
        needles = ("flux_vae", "flux-vae")
    elif family in {"SDXL", "Pony"}:
        needles = ("sdxl_vae", "sdxl-vae", "sdxl.vae", "sdxl")
    elif family == "SD 1.5":
        needles = ("vae-ft-mse", "vae_ft_mse", "sd15", "sd-vae")
    else:
        needles = ("ae.safetensors", "ae.sft", "sdxl", "vae")
    chosen = _find_named(vaes, *needles)
    return chosen or vaes[0]


def _pick_clip_names(family: str, clips: list[str], clip: str | None) -> list[str]:
    if clip:
        if family == "Flux":
            pool = _unique_names([clip, *clips])
            clip_l = clip if _is_clip_l(clip) else _find_named(pool, "clip_l", "clip-l")
            t5 = clip if _is_t5(clip) else _find_named(pool, "t5xxl", "t5_xxl", "t5-xxl", "t5")
            if clip_l and t5 and clip_l != t5:
                return [clip_l, t5]
        return [clip]
    if not clips:
        return []
    if family == "Flux":
        clip_l = _find_named(clips, "clip_l", "clip-l")
        t5 = _find_named(clips, "t5xxl", "t5_xxl", "t5-xxl", "t5")
        if clip_l and t5 and clip_l != t5:
            return [clip_l, t5]
        return []
    if family == "Z-Image":
        chosen = _find_named(
            clips,
            "qwen_3_4b",
            "qwen3_4b",
            "qwen-3-4b",
            "qwen3-4b",
            "qwen_3-4b",
        )
        return [chosen] if chosen else []
    if family == "Qwen Image":
        chosen = _find_named(
            clips,
            "qwen_2.5_vl",
            "qwen2.5_vl",
            "qwen_2.5-vl",
            "qwen2.5-vl",
            "qwen2_5_vl",
            "qwen_2_5_vl",
        )
        if chosen:
            return [chosen]
        vl = next((name for name in clips if "qwen" in _asset_stem(name) and "vl" in _asset_stem(name)), None)
        return [vl] if vl else []
    if family in {"SDXL", "Pony", "SD 1.5"}:
        clip_l = _find_named(clips, "clip_l", "clip-l")
        if clip_l:
            return [clip_l]
    non_t5 = [name for name in clips if "t5" not in _asset_stem(name)]
    return [non_t5[0] if non_t5 else clips[0]]


def _is_clip_l(name: str) -> bool:
    stem = _asset_stem(name)
    return "clip_l" in stem or "clip-l" in stem


def _is_t5(name: str) -> bool:
    return "t5" in _asset_stem(name)


def _clip_type(family: str) -> str:
    return {
        "Flux": "flux",
        "Qwen Image": "qwen_image",
        "Z-Image": "lumina2",
        "SDXL": "stable_diffusion",
        "SD 1.5": "stable_diffusion",
        "Pony": "stable_diffusion",
    }.get(family, "stable_diffusion")


def _missing_clip_message(family: str) -> str:
    if family == "Z-Image":
        return (
            "Z-Image needs the Qwen3-4B text encoder (qwen_3_4b.safetensors) with CLIP type lumina2. "
            "Install it in ComfyUI models/text_encoders or models/clip, then refresh models."
        )
    if family == "Flux":
        return (
            "Flux needs both clip_l and t5xxl text encoders. "
            "Install clip_l.safetensors and t5xxl in ComfyUI models/clip or models/text_encoders, then refresh models."
        )
    if family == "Qwen Image":
        return (
            "Qwen Image needs a Qwen2.5-VL text encoder (for example qwen_2.5_vl_7b.safetensors) "
            "with CLIP type qwen_image. Install it in ComfyUI models/text_encoders or models/clip, then refresh models."
        )
    return "This diffusion model needs a matching CLIP / text encoder. Refresh ComfyUI models or use a checkpoint."


def _missing_vae_message(family: str) -> str:
    if family in {"Flux", "Z-Image", "Qwen Image"}:
        return (
            f"{family} needs a VAE such as ae.safetensors. "
            "Install it in ComfyUI models/vae, then refresh models."
        )
    return "This diffusion model needs a VAE. Refresh ComfyUI models or use a checkpoint."


def _replace_placeholders(value: Any, replacements: dict[str, str]) -> Any:
    if isinstance(value, str):
        if value == "{{SEED}}":
            try:
                return int(replacements["{{SEED}}"])
            except (KeyError, ValueError):
                return replacements.get("{{SEED}}", value)
        updated = value
        for needle, replacement in replacements.items():
            updated = updated.replace(needle, replacement)
        return updated
    if isinstance(value, list):
        return [_replace_placeholders(item, replacements) for item in value]
    if isinstance(value, dict):
        return {key: _replace_placeholders(item, replacements) for key, item in value.items()}
    return value


def _poll_history(
    client: httpx.Client,
    base_url: str,
    prompt_id: str,
    *,
    timeout_seconds: float,
    poll_interval: float,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        response = client.get(f"{base_url}/history/{prompt_id}")
        response.raise_for_status()
        payload = response.json()
        entry = payload.get(prompt_id) if isinstance(payload, dict) else None
        if isinstance(entry, dict):
            status = entry.get("status") or {}
            status_str = str(status.get("status_str") or "")
            if status_str == "error" or _history_error_message(entry):
                raise ComfyUIError(_history_error_message(entry) or "ComfyUI reported an execution error.")
            outputs = entry.get("outputs") or {}
            if outputs:
                return entry
            if status.get("completed") and not outputs:
                raise ComfyUIError("ComfyUI finished without returning any images.")
        time.sleep(poll_interval)
    raise ComfyUIError("Timed out waiting for ComfyUI to finish the image.")


def _history_error_message(entry: dict[str, Any]) -> str | None:
    status = entry.get("status") or {}
    messages = status.get("messages") or []
    for item in messages:
        if not isinstance(item, list | tuple) or len(item) < 2:
            continue
        kind, detail = item[0], item[1]
        if kind == "execution_error":
            if isinstance(detail, dict):
                node = detail.get("node_type") or detail.get("node_id") or "node"
                message = detail.get("exception_message") or detail.get("exception_type") or "execution error"
                return f"ComfyUI error in {node}: {message}"
            return str(detail)
    if str(status.get("status_str") or "") == "error":
        return "ComfyUI reported an execution error."
    return None


def _collect_output_images(entry: dict[str, Any]) -> list[dict[str, str]]:
    images: list[dict[str, str]] = []
    outputs = entry.get("outputs") or {}
    if not isinstance(outputs, dict):
        return images
    for node_output in outputs.values():
        if not isinstance(node_output, dict):
            continue
        for image in node_output.get("images") or []:
            if isinstance(image, dict) and image.get("filename"):
                images.append(
                    {
                        "filename": str(image["filename"]),
                        "subfolder": str(image.get("subfolder") or ""),
                        "type": str(image.get("type") or "output"),
                    }
                )
    return images


def _save_output_images(
    client: httpx.Client,
    base_url: str,
    images: list[dict[str, str]],
    output_dir: Path,
    *,
    metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    stamp = timestamp_slug()
    saved: list[dict[str, Any]] = []
    for index, image in enumerate(images):
        response = client.get(
            f"{base_url}/view",
            params={
                "filename": image["filename"],
                "subfolder": image["subfolder"],
                "type": image["type"],
            },
        )
        response.raise_for_status()
        filename = f"{stamp}_{index}.png"
        path = output_dir / filename
        if path.exists():
            filename = f"{stamp}_{uuid.uuid4().hex[:6]}_{index}.png"
            path = output_dir / filename
        path.write_bytes(response.content)
        record_meta = {
            **metadata,
            "filename": filename,
            "comfy_filename": image["filename"],
            "created_at": utc_now(),
            "index": index,
        }
        path.with_suffix(".json").write_text(
            json.dumps(record_meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        saved.append(
            {
                "id": path.stem,
                "filename": filename,
                "url": f"/api/comfyui/images/{filename}",
                "metadata": record_meta,
            }
        )
    return saved


def _format_queue_error(payload: dict[str, Any]) -> str:
    error = payload.get("error")
    if isinstance(error, dict):
        message = error.get("message") or error.get("type") or json.dumps(error)
    elif error:
        message = str(error)
    else:
        message = "ComfyUI rejected the workflow."
    node_errors = payload.get("node_errors") or {}
    if node_errors:
        return f"{message} ({json.dumps(node_errors, ensure_ascii=False)[:400]})"
    return str(message)


def studio_config_path() -> Path:
    """Return the persisted studio settings JSON path."""
    return user_data_dir() / "studio_config.json"


def extra_model_paths_file() -> Path:
    """Return the generated extra_model_paths.yaml path in app data."""
    return user_data_dir() / "extra_model_paths.yaml"


def load_studio_config() -> dict[str, Any]:
    path = studio_config_path()
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def save_studio_config(updates: dict[str, Any]) -> dict[str, Any]:
    payload = load_studio_config()
    payload.update({key: value for key, value in updates.items() if value is not None})
    path = studio_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return payload


def load_comfyui_config() -> dict[str, Any]:
    stored = load_studio_config().get("comfyui")
    return stored if isinstance(stored, dict) else {}


def save_comfyui_config(
    *,
    comfyui_dir: str | None = None,
    comfyui_models_dir: str | None = None,
    comfyui_url: str | None = None,
    comfyui_extra_args: str | list[str] | None = None,
) -> dict[str, Any]:
    current = load_comfyui_config()
    if comfyui_dir is not None:
        current["comfyui_dir"] = str(comfyui_dir).strip()
    if comfyui_models_dir is not None:
        current["comfyui_models_dir"] = str(comfyui_models_dir).strip()
    if comfyui_url is not None:
        current["comfyui_url"] = str(comfyui_url).strip() or DEFAULT_COMFYUI_URL
    if comfyui_extra_args is not None:
        current["comfyui_extra_args"] = comfyui_extra_args
    save_studio_config({"comfyui": current})
    models_dir = str(current.get("comfyui_models_dir") or "").strip()
    if models_dir:
        write_extra_model_paths(Path(models_dir).expanduser())
    return current


def _local_appdata_dir() -> Path:
    home = Path.home()
    return Path(os.environ.get("LOCALAPPDATA") or (home / "AppData" / "Local"))


def _comfy_desktop_install_roots() -> list[Path]:
    """Return Comfy Desktop install parent folders for Windows, macOS, and Linux."""
    home = Path.home()
    local_app = _local_appdata_dir()
    raw = [
        local_app / "Comfy-Desktop" / "ComfyUI-Installs",
        home / "ComfyUI-Installs",
        home / "Library" / "Application Support" / "Comfy-Desktop" / "ComfyUI-Installs",
        home / ".local" / "share" / "Comfy-Desktop" / "ComfyUI-Installs",
    ]
    return _unique_paths(raw)


def _desktop_comfyui_candidates() -> list[Path]:
    """Return Comfy Desktop ComfyUI folders, including the default named install."""
    candidates: list[Path] = []
    for installs_root in _comfy_desktop_install_roots():
        candidates.append(installs_root / "ComfyUI" / "ComfyUI")
        candidates.append(installs_root / "ComfyUI")
        if not installs_root.is_dir():
            continue
        try:
            children = sorted(path for path in installs_root.iterdir() if path.is_dir())
        except OSError:
            continue
        for child in children:
            candidates.append(child / "ComfyUI")
            candidates.append(child)
    return _unique_paths(candidates)


def candidate_comfyui_dirs() -> list[Path]:
    """Return common Windows and POSIX ComfyUI install locations."""
    home = Path.home()
    local_app = _local_appdata_dir()
    raw = [
        os.environ.get("COMFYUI_DIR") or "",
        r"C:\ComfyUI_windows_portable",
        r"C:\ComfyUI",
        r"D:\ComfyUI_windows_portable",
        r"D:\ComfyUI",
        str(home / "ComfyUI_windows_portable"),
        str(home / "ComfyUI"),
        str(home / "Desktop" / "ComfyUI_windows_portable"),
        str(home / "Documents" / "ComfyUI"),
        str(local_app / "Programs" / "@comfyorgcomfyui-electron" / "resources" / "ComfyUI"),
        str(home / "comfyui"),
        "/opt/ComfyUI",
    ]
    paths = _unique_paths(Path(item).expanduser() for item in raw if str(item or "").strip())
    paths.extend(path for path in _desktop_comfyui_candidates() if path not in paths)
    return paths


def detect_comfyui_shared_models_dir(comfyui_dir: str | Path | None = None) -> Path | None:
    """Find the Comfy Desktop shared models folder, if it exists."""
    candidates: list[Path] = []
    if comfyui_dir:
        root = Path(comfyui_dir).expanduser()
        candidates.extend(
            [
                root / ".." / ".." / "ComfyUI-Shared" / "models",
                root / ".." / ".." / ".." / "ComfyUI-Shared" / "models",
            ]
        )
        for parent in (root, *root.parents):
            candidates.append(parent / "ComfyUI-Shared" / "models")
            if parent.name == "ComfyUI-Installs":
                candidates.append(parent.parent / "ComfyUI-Shared" / "models")
                break
    local_app = _local_appdata_dir()
    home = Path.home()
    candidates.extend(
        [
            local_app / "Comfy-Desktop" / "ComfyUI-Shared" / "models",
            home / "ComfyUI-Shared" / "models",
            home / "Library" / "Application Support" / "Comfy-Desktop" / "ComfyUI-Shared" / "models",
            home / ".local" / "share" / "Comfy-Desktop" / "ComfyUI-Shared" / "models",
        ]
    )
    for candidate in _unique_paths(candidates):
        if candidate.is_dir():
            return candidate.resolve()
    return None


def detect_comfyui_installs() -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for candidate in candidate_comfyui_dirs():
        resolved = resolve_comfyui_install(candidate)
        if not resolved:
            continue
        key = str(resolved["root"])
        if key in seen:
            continue
        seen.add(key)
        found.append(resolved)
    return found


def resolve_comfyui_install(path: str | Path | None) -> dict[str, Any] | None:
    """Resolve a ComfyUI root, portable bundle, or inner ComfyUI folder."""
    if not path:
        return None
    root = Path(path).expanduser()
    if not root.exists():
        return None
    layouts = [
        (root / "ComfyUI" / "main.py", root, root / "ComfyUI"),
        (root / "main.py", root, root),
        (root.parent / "main.py", root.parent, root.parent),
    ]
    for main_py, install_root, comfy_root in layouts:
        if not main_py.is_file():
            continue
        python = _detect_python(install_root, comfy_root)
        models_dir = comfy_root / "models"
        return {
            "root": str(install_root.resolve()),
            "comfy_root": str(comfy_root.resolve()),
            "main_py": str(main_py.resolve()),
            "python": str(python) if python else sys.executable,
            "models_dir": str(models_dir),
            "kind": _install_kind(install_root, python),
        }
    return None


def write_extra_model_paths(models_dir: Path, dest: Path | None = None) -> Path:
    """Write a ComfyUI extra_model_paths.yaml mapping an external models root."""
    target = dest or extra_model_paths_file()
    base = models_dir.expanduser().resolve()
    lines = [
        "local_llm_agent:",
        f"    base_path: {_yaml_scalar(base.as_posix())}",
    ]
    for key in EXTRA_PATH_KEYS:
        lines.append(f"    {key}: {key}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def scan_disk_assets(
    *,
    comfyui_dir: str | Path | None = None,
    models_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Scan ComfyUI and extra model folders even before ComfyUI is launched."""
    roots = _model_roots(comfyui_dir=comfyui_dir, models_dir=models_dir)
    folders: dict[str, Any] = {}
    inventory: dict[str, list[str]] = {key: [] for key in ASSET_FOLDERS}
    missing_hints: list[str] = []
    for category, names in ASSET_FOLDERS.items():
        entries: list[dict[str, Any]] = []
        models: list[str] = []
        exists_any = False
        for root in roots:
            for folder_name in names:
                folder = root / folder_name
                exists = folder.is_dir()
                exists_any = exists_any or exists
                found = _scan_model_files(folder) if exists else []
                entries.append(
                    {
                        "path": str(folder),
                        "exists": exists,
                        "count": len(found),
                        "models": found,
                    }
                )
                for name in found:
                    if name not in models:
                        models.append(name)
        inventory[category] = models
        hint = None
        if not exists_any or not models:
            expected = EXPECTED_FOLDER_HINTS[category]
            hint = f"No {ASSET_LABELS[category]} found. Expected folder: {expected}"
            missing_hints.append(hint)
        folders[category] = {
            "exists": exists_any,
            "count": len(models),
            "models": models,
            "paths": entries,
            "hint": hint,
            "expected": EXPECTED_FOLDER_HINTS[category],
        }
    return {
        "roots": [str(path) for path in roots],
        "folders": folders,
        "inventory": inventory,
        "missing_hints": missing_hints,
    }


def scan_comfy_assets(base_url: str | None = None) -> dict[str, Any]:
    """Return live ComfyUI catalog data plus a direct disk scan."""
    config = _effective_comfyui_paths()
    catalog = probe_comfyui(base_url or load_comfyui_config().get("comfyui_url"))
    disk = scan_disk_assets(
        comfyui_dir=config.get("comfyui_dir"),
        models_dir=config.get("comfyui_models_dir"),
    )
    live = {
        "checkpoints": _model_names(catalog.get("checkpoints")),
        "diffusion_models": _model_names(catalog.get("diffusion_models")),
        "loras": _model_names(catalog.get("loras")),
        "vaes": _model_names(catalog.get("vaes")),
        "controlnets": _model_names(catalog.get("controlnets")),
        "upscalers": _model_names(catalog.get("upscalers")),
        "text_encoders": _model_names(catalog.get("text_encoders") or catalog.get("clips")),
    }
    merged: dict[str, list[str]] = {}
    for key in ASSET_FOLDERS:
        names: list[str] = []
        for name in [*(live.get(key) or []), *(disk["inventory"].get(key) or [])]:
            if name and name not in names:
                names.append(name)
        merged[key] = names
    return {
        "ok": True,
        "connected": bool(catalog.get("connected")),
        "base_url": catalog.get("base_url"),
        "live": live,
        "disk": disk,
        "checkpoints": tagged_models(merged["checkpoints"]),
        "diffusion_models": tagged_models(merged["diffusion_models"]),
        "loras": merged["loras"],
        "vaes": merged["vaes"],
        "controlnets": merged["controlnets"],
        "upscalers": merged["upscalers"],
        "text_encoders": merged["text_encoders"],
        "clips": merged["text_encoders"],
        "folders": disk["folders"],
        "missing_hints": disk["missing_hints"],
        "hint": catalog.get("hint"),
        "error": catalog.get("error"),
    }


class ComfyUIManager:
    """Detect, configure, launch, and stop a local ComfyUI process."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._process: subprocess.Popen[str] | None = None
        self._logs: deque[str] = deque(maxlen=LOG_LINE_LIMIT)
        self._reader: threading.Thread | None = None
        self._started_by_app = False

    def config_payload(self) -> dict[str, Any]:
        saved = load_comfyui_config()
        detected = detect_comfyui_installs()
        paths = _effective_comfyui_paths(saved=saved, detected=detected)
        comfyui_dir = str(paths.get("comfyui_dir") or "")
        url = str(saved.get("comfyui_url") or os.getenv("COMFYUI_BASE_URL") or DEFAULT_COMFYUI_URL)
        reachable = _url_reachable(url)
        managed = self.managed_running()
        status = "running" if reachable else ("starting" if managed else "stopped")
        return {
            "ok": True,
            "comfyui_dir": comfyui_dir,
            "comfyui_models_dir": str(paths.get("comfyui_models_dir") or ""),
            "comfyui_url": url,
            "comfyui_extra_args": saved.get("comfyui_extra_args") or "",
            "detected_installs": detected,
            "managed_running": managed,
            "reachable": reachable,
            "status": status,
            "pid": self._process.pid if managed and self._process is not None else None,
            "recent_logs": self.recent_logs(),
            "extra_model_paths": str(extra_model_paths_file()) if extra_model_paths_file().is_file() else None,
        }

    def recent_logs(self) -> list[str]:
        with self._lock:
            return list(self._logs)

    def managed_running(self) -> bool:
        process = self._process
        return bool(self._started_by_app and process is not None and process.poll() is None)

    def launch(
        self,
        comfyui_dir: str | None = None,
        models_dir: str | None = None,
        extra_args: str | list[str] | None = None,
        *,
        wait_seconds: float = LAUNCH_WAIT_SECONDS,
    ) -> dict[str, Any]:
        if any(value is not None for value in (comfyui_dir, models_dir, extra_args)):
            saved = save_comfyui_config(
                comfyui_dir=comfyui_dir,
                comfyui_models_dir=models_dir,
                comfyui_extra_args=extra_args,
            )
        else:
            saved = load_comfyui_config()
        url = str(saved.get("comfyui_url") or DEFAULT_COMFYUI_URL)
        if _url_reachable(url):
            payload = self.config_payload()
            payload.update({"already_running": True, "started": False, "ready": True})
            return payload

        install = resolve_comfyui_install(saved.get("comfyui_dir")) or (
            detect_comfyui_installs()[0] if detect_comfyui_installs() else None
        )
        if not install:
            raise ComfyUIError(
                "Could not find a ComfyUI install. Set the ComfyUI folder in Settings → Connections & Updates."
            )
        if not saved.get("comfyui_dir"):
            save_comfyui_config(comfyui_dir=str(install["root"]))

        extra_config = None
        models_root = str(saved.get("comfyui_models_dir") or models_dir or "").strip()
        if not models_root:
            shared = detect_comfyui_shared_models_dir(saved.get("comfyui_dir") or install["root"])
            if shared:
                models_root = str(shared)
                save_comfyui_config(comfyui_models_dir=models_root)
        if models_root:
            extra_config = write_extra_model_paths(Path(models_root))

        host, port = _listen_target(url)
        command = [
            str(install["python"]),
            str(install["main_py"]),
            "--listen",
            host,
            "--port",
            str(port),
        ]
        if extra_config is not None:
            command.extend(["--extra-model-paths-config", str(extra_config)])
        command.extend(_split_extra_args(extra_args if extra_args is not None else saved.get("comfyui_extra_args")))

        kwargs: dict[str, Any] = {
            "cwd": str(Path(install["main_py"]).parent),
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "bufsize": 1,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = CREATE_NO_WINDOW
        with self._lock:
            if self.managed_running():
                payload = self.config_payload()
                payload.update({"already_running": True, "started": False, "ready": _url_reachable(url)})
                return payload
            self._logs.clear()
            self._append_log(f"Launching: {' '.join(command)}")
            process = subprocess.Popen(command, **kwargs)
            self._process = process
            self._started_by_app = True
            self._reader = threading.Thread(target=self._read_logs, args=(process,), daemon=True)
            self._reader.start()

        ready = _wait_until_ready(url, timeout=wait_seconds, process=self._process)
        payload = self.config_payload()
        payload.update(
            {
                "already_running": False,
                "started": True,
                "ready": ready,
                "command": command,
            }
        )
        if not ready and self._process is not None and self._process.poll() is not None:
            payload["ok"] = False
            payload["error"] = "ComfyUI exited during startup. Check the startup log."
        return payload

    def stop(self) -> dict[str, Any]:
        with self._lock:
            process = self._process
            started = self._started_by_app
        if not started or process is None:
            payload = self.config_payload()
            payload.update({"stopped": False, "reason": "ComfyUI was not launched by this app."})
            return payload
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=4)
        with self._lock:
            self._append_log("ComfyUI stopped.")
            self._process = None
            self._started_by_app = False
        payload = self.config_payload()
        payload.update({"stopped": True})
        return payload

    def _read_logs(self, process: subprocess.Popen[str]) -> None:
        stream = process.stdout
        if stream is None:
            return
        try:
            for line in stream:
                self._append_log(line.rstrip("\n"))
        except Exception:  # noqa: BLE001 - log reader must not crash the UI process
            return

    def _append_log(self, line: str) -> None:
        text = (line or "").rstrip()
        if not text:
            return
        with self._lock:
            self._logs.append(text)


_MANAGER: ComfyUIManager | None = None


def get_comfyui_manager() -> ComfyUIManager:
    global _MANAGER
    if _MANAGER is None:
        _MANAGER = ComfyUIManager()
    return _MANAGER


def reset_comfyui_manager() -> ComfyUIManager:
    """Replace the process-wide manager. Used by tests."""
    global _MANAGER
    if _MANAGER is not None:
        with contextlib.suppress(Exception):
            _MANAGER.stop()
    _MANAGER = ComfyUIManager()
    return _MANAGER


def _detect_python(install_root: Path, comfy_root: Path) -> Path | None:
    candidates = [
        install_root / "python_embeded" / "python.exe",
        install_root / "python_embedded" / "python.exe",
        comfy_root / "venv" / "Scripts" / "python.exe",
        comfy_root / ".venv" / "Scripts" / "python.exe",
        install_root / "venv" / "Scripts" / "python.exe",
        install_root / ".venv" / "Scripts" / "python.exe",
        comfy_root.parent / "standalone-env" / "python.exe",
        install_root / "standalone-env" / "python.exe",
        comfy_root / "venv" / "bin" / "python",
        comfy_root / ".venv" / "bin" / "python",
        install_root / "venv" / "bin" / "python",
        install_root / ".venv" / "bin" / "python",
        comfy_root.parent / "standalone-env" / "bin" / "python",
        install_root / "standalone-env" / "bin" / "python",
        comfy_root.parent / "standalone-env" / "python",
        install_root / "standalone-env" / "python",
    ]
    for path in candidates:
        if path.is_file():
            return path
    if (comfy_root / "main.py").is_file() or (install_root / "main.py").is_file():
        return Path(sys.executable)
    return None


def _install_kind(install_root: Path, python: Path | None) -> str:
    if (install_root / "python_embeded" / "python.exe").is_file() or (
        install_root / "python_embedded" / "python.exe"
    ).is_file():
        return "portable"
    python_text = str(python).replace("\\", "/") if python else ""
    if "venv" in python_text or "standalone-env" in python_text:
        return "venv"
    return "system"


def _model_roots(
    *,
    comfyui_dir: str | Path | None,
    models_dir: str | Path | None,
) -> list[Path]:
    roots: list[Path] = []
    install = resolve_comfyui_install(comfyui_dir) if comfyui_dir else None
    if install:
        roots.append(Path(install["models_dir"]))
    elif not comfyui_dir:
        detected = detect_comfyui_installs()
        if detected:
            roots.append(Path(detected[0]["models_dir"]))
    extra = Path(models_dir).expanduser() if models_dir else None
    if extra:
        if (extra / "models").is_dir() and not any((extra / name).is_dir() for name in EXTRA_PATH_KEYS):
            extra = extra / "models"
        roots.append(extra)
    elif not models_dir:
        shared = detect_comfyui_shared_models_dir(comfyui_dir)
        if shared:
            roots.append(shared)
    unique: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        key = str(root)
        if key in seen:
            continue
        seen.add(key)
        unique.append(root)
    return unique


def _unique_paths(paths: Any) -> list[Path]:
    unique: list[Path] = []
    seen: set[str] = set()
    for item in paths:
        path = item if isinstance(item, Path) else Path(item)
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique


def _effective_comfyui_paths(
    *,
    saved: dict[str, Any] | None = None,
    detected: list[dict[str, Any]] | None = None,
) -> dict[str, str]:
    """Fill empty saved ComfyUI paths from auto-detected installs and shared models."""
    stored = saved if saved is not None else load_comfyui_config()
    installs = detected if detected is not None else detect_comfyui_installs()
    comfyui_dir = str(stored.get("comfyui_dir") or "").strip()
    if not comfyui_dir and installs:
        comfyui_dir = str(installs[0]["root"])
    models_dir = str(stored.get("comfyui_models_dir") or "").strip()
    if not models_dir:
        shared = detect_comfyui_shared_models_dir(comfyui_dir or None)
        if shared:
            models_dir = str(shared)
    return {"comfyui_dir": comfyui_dir, "comfyui_models_dir": models_dir}


def _scan_model_files(folder: Path) -> list[str]:
    names: list[str] = []
    if not folder.is_dir():
        return names
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in MODEL_EXTENSIONS:
            continue
        relative = path.relative_to(folder).as_posix()
        names.append(relative)
    return names


def _model_names(values: Any) -> list[str]:
    names: list[str] = []
    for item in values or []:
        name = item.get("name") if isinstance(item, dict) else item
        text = str(name or "").strip()
        if text and text not in names:
            names.append(text)
    return names


def _yaml_scalar(value: str) -> str:
    if re.search(r"[:#{}[\],&*?|<>=!%@`]", value) or " " in value or "\\" in value:
        escaped = value.replace("'", "''")
        return f"'{escaped}'"
    return value


def _split_extra_args(value: str | list[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    return [part for part in str(value).split() if part]


def _listen_target(url: str) -> tuple[str, int]:
    parsed = urlparse(resolve_comfyui_url(url))
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8188
    return host, int(port)


def _url_reachable(url: str) -> bool:
    try:
        resolved = resolve_comfyui_url(url)
    except ValueError:
        return False
    try:
        with httpx.Client(timeout=PROBE_TIMEOUT) as client:
            return _probe_reachable(client, resolved)
    except Exception:  # noqa: BLE001
        return False


def _wait_until_ready(
    url: str,
    *,
    timeout: float,
    process: subprocess.Popen[str] | None,
) -> bool:
    deadline = time.monotonic() + max(0.0, timeout)
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            return False
        if _url_reachable(url):
            catalog = probe_comfyui(url)
            if catalog.get("connected"):
                return True
        time.sleep(0.4)
    return _url_reachable(url)
