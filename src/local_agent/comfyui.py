"""ComfyUI HTTP client, catalog discovery, and workflow builder."""

from __future__ import annotations

import json
import os
import random
import re
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from local_agent.tracing import timestamp_slug, utc_now

DEFAULT_COMFYUI_URL = "http://127.0.0.1:8188"
OFFLINE_HINT = "Start ComfyUI on http://127.0.0.1:8188 or enter your ComfyUI URL above"
PROBE_TIMEOUT = httpx.Timeout(3.0)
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
    """Return a normalized ComfyUI base URL from the request, env, or default."""
    raw = (url or os.getenv("COMFYUI_BASE_URL") or DEFAULT_COMFYUI_URL).strip().rstrip("/")
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("ComfyUI URL must be an http(s) address such as http://127.0.0.1:8188.")
    return raw


def infer_family(filename: str) -> str:
    """Guess a model family badge from a checkpoint or UNET filename."""
    name = filename.lower().replace("\\", "/")
    stem = Path(name).name
    if "qwen" in stem:
        return "Qwen Image"
    if "z-image" in stem or "zimage" in stem or "z_image" in stem:
        return "Z-Image"
    if "flux" in stem:
        return "Flux"
    if "pony" in stem:
        return "Pony"
    if any(token in stem for token in ("sdxl", "sd_xl", "sd-xl", ".xl.", "_xl_", "-xl-")):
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
    resolved_steps = int(steps) if steps is not None else QUALITY_STEPS.get(quality, 24)
    resolved_cfg = float(cfg) if cfg is not None else _default_cfg(family)
    editing = bool(source_image)
    resolved_denoise = _resolve_denoise(denoise, editing=editing)
    resolved_sampler = sampler_name or "euler"
    resolved_scheduler = scheduler or "normal"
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
        workflow["5"] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["4", 0], "vae": vae_ref},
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
            "class_type": "EmptyLatentImage",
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
    if family in {"Flux", "Z-Image"}:
        return 1.0
    return 7.0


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
    clip_names = [name for name in ([clip] if clip else []) + list(clips) if name]
    if family == "Flux" and len(clip_names) >= 2:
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
        raise ValueError("UNET workflows need a CLIP model. Refresh ComfyUI models or use a checkpoint.")
    vae_name = vae or _pick_vae_name([])
    if not vae_name:
        raise ValueError("UNET workflows need a VAE. Refresh ComfyUI models or use a checkpoint.")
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
    chosen_vae = vae or _pick_vae_name(vaes)
    chosen_clips = _pick_clip_names(family, clips, clip)
    chosen_clip = chosen_clips[0] if chosen_clips else None
    return chosen_vae, chosen_clip, chosen_clips


def _pick_vae_name(vaes: list[str]) -> str | None:
    if not vaes:
        return None
    lowered = [(name, name.lower()) for name in vaes]
    for needle in ("ae.safetensors", "ae.sft", "flux", "sdxl", "vae"):
        for name, low in lowered:
            if needle in low:
                return name
    return vaes[0]


def _pick_clip_names(family: str, clips: list[str], clip: str | None) -> list[str]:
    if clip:
        extras = [name for name in clips if name != clip]
        return [clip, *extras]
    if not clips:
        return []
    if family == "Flux":
        clip_l = next((name for name in clips if "clip_l" in name.lower() or "clip-l" in name.lower()), None)
        t5 = next((name for name in clips if "t5" in name.lower()), None)
        if clip_l and t5:
            return [clip_l, t5]
    return [clips[0]]


def _clip_type(family: str) -> str:
    return {
        "Flux": "flux",
        "Qwen Image": "qwen_image",
        "Z-Image": "lumina2",
        "SDXL": "stable_diffusion",
        "SD 1.5": "stable_diffusion",
        "Pony": "stable_diffusion",
    }.get(family, "stable_diffusion")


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
