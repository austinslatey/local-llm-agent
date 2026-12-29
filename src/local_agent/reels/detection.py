"""Scan and rank local models, voices, and engines for short vertical reels."""

from __future__ import annotations

import re
from typing import Any

from local_agent.comfyui import describe_unet_pairing, infer_family, scan_comfy_assets
from local_agent.config import Settings
from local_agent.hardware import HardwareInfo, detect_hardware, effective_vram_gb, primary_gpu
from local_agent.llm import probe_server
from local_agent.reels.models import VoiceInfo
from local_agent.reels.tts import tts_capabilities

SPEED_TOKENS = ("schnell", "turbo", "lightning", "lcm", "hyper", "flash", "dmd")
PHOTOREAL_TOKENS = ("realvis", "juggernaut", "epicrealism", "photon", "realistic", "realism")
STYLIZED_TOKENS = ("dreamshaper", "pony", "anime", "toon", "comic", "illustration")
PORTRAIT_TOKENS = ("portrait", "9:16", "9x16", "vertical", "reel")
QUALITY_BY_FAMILY = {
    "Flux": 5.0,
    "Qwen Image": 4.4,
    "Z-Image": 4.3,
    "SDXL": 4.0,
    "Pony": 3.6,
    "Model": 3.0,
    "SD 1.5": 2.2,
}
VRAM_BY_FAMILY = {
    "Flux": 12.0,
    "Qwen Image": 10.0,
    "Z-Image": 8.0,
    "SDXL": 8.0,
    "Pony": 8.0,
    "Model": 6.0,
    "SD 1.5": 4.0,
}
TONE_VISUAL_TOKENS: dict[str, tuple[str, ...]] = {
    "calm": PHOTOREAL_TOKENS + ("cinematic", "soft"),
    "storytelling": PHOTOREAL_TOKENS + ("cinematic", "dreamshaper", "film"),
    "educational": ("sdxl", "flux", "clean", "studio"),
    "energetic": SPEED_TOKENS + ("dreamshaper", "vivid"),
    "bold": SPEED_TOKENS + ("pony", "flux", "contrast"),
}
TONE_VOICE_TOKENS: dict[str, tuple[str, ...]] = {
    "calm": ("lessac", "alba", "female", "warm", "jenny", "samantha", "f"),
    "storytelling": ("lessac", "ryan", "alan", "narrat", "david"),
    "educational": ("joe", "alan", "amy", "conversational", "en-us", "english"),
    "energetic": ("amy", "ryan", "guy", "crisp", "en-us", "english"),
    "bold": ("ryan", "joe", "guy", "deep", "male", "en-us"),
}
TONE_MUSIC = {
    "energetic": "upbeat",
    "educational": "lofi",
    "storytelling": "cinematic",
    "bold": "hype",
    "calm": "lofi",
}
LLM_FAMILY_BONUS = (
    ("qwen", 1.6),
    ("llama", 1.3),
    ("mistral", 1.2),
    ("gemma", 1.2),
    ("phi", 1.0),
    ("deepseek", 0.8),
)
_SIZE_RE = re.compile(r"(?<!\d)(\d+(?:\.\d+)?)\s*b\b", re.IGNORECASE)


def detect_reel_models(
    settings: Settings | None = None,
    *,
    tone: str = "energetic",
    duration_seconds: int = 30,
    visual_style: str | None = None,
    hardware: HardwareInfo | None = None,
    comfy_catalog: dict[str, Any] | None = None,
    llm_probe: dict[str, Any] | None = None,
    voices: list[VoiceInfo] | list[dict[str, Any]] | None = None,
    comfy_connected: bool | None = None,
) -> dict[str, Any]:
    """Scan local resources and rank a compatible stack for 9:16 reels."""
    snapshot = hardware or detect_hardware()
    gpu = primary_gpu(snapshot)
    vram = effective_vram_gb(snapshot)
    catalog = comfy_catalog if comfy_catalog is not None else _safe_comfy_catalog()
    connected = bool(catalog.get("connected")) if comfy_connected is None else bool(comfy_connected)
    probe = llm_probe if llm_probe is not None else _safe_llm_probe(settings)
    voice_rows = _normalize_voices(voices)
    tone_key = tone if tone in TONE_VISUAL_TOKENS else "energetic"
    duration = max(15, min(45, int(duration_seconds or 30)))
    style = (visual_style or "").strip().lower()

    visual_ranked = _rank_visual_models(catalog, tone=tone_key, duration=duration, vram=vram, style=style)
    llm_ranked = _rank_llm_models(probe, vram=vram, ram=snapshot.ram_total_gb, duration=duration)
    voice_ranked = _rank_voices(voice_rows, tone=tone_key)
    lora_ranked = _rank_loras(catalog.get("loras") or [], tone=tone_key, style=style)

    best_visual = visual_ranked[0] if visual_ranked else None
    best_llm = llm_ranked[0] if llm_ranked else None
    best_voice = voice_ranked[0] if voice_ranked else None
    best_lora = lora_ranked[0] if lora_ranked and lora_ranked[0]["score"] >= 1.2 else None

    use_comfy = bool(connected and best_visual and best_visual.get("name"))
    visual_engine = "comfyui" if use_comfy else "kinetic"
    checkpoint = best_visual["name"] if use_comfy else None
    family = best_visual.get("family") if best_visual else ""
    kind = best_visual.get("kind") if best_visual else ""
    clip_name, vae_name, pairing_note = _companions_for(catalog, checkpoint, family, kind)
    if use_comfy and not vae_name:
        vae_name = _first_name(catalog.get("vaes"))
    if use_comfy and not clip_name:
        clip_name = _first_name(catalog.get("text_encoders") or catalog.get("clips"))

    llm_name = best_llm["name"] if best_llm else None
    voice_id = best_voice["id"] if best_voice else "auto"
    voice_label = best_voice["label"] if best_voice else "Silent fallback"
    music = TONE_MUSIC.get(tone_key, "upbeat")

    visual_vram = float(best_visual["vram_gb"]) if use_comfy and best_visual else 0.0
    llm_vram = float(best_llm["vram_gb"]) if best_llm else 0.0
    estimated_vram = round(visual_vram + llm_vram, 1) if (visual_vram or llm_vram) else 0.0

    statuses = {
        "visual": "ready" if use_comfy else "fallback",
        "checkpoint": "ready" if checkpoint else "not_found",
        "lora": "ready" if best_lora else ("ready" if (catalog.get("loras") or []) else "not_found"),
        "clip": "ready" if clip_name else "not_found",
        "vae": "ready" if vae_name else "not_found",
        "llm": "ready" if llm_name else "not_found",
        "voice": "ready" if best_voice and best_voice.get("local") else ("fallback" if best_voice else "not_found"),
    }
    if not best_voice:
        statuses["voice"] = "fallback"

    visual_label = (
        f"Visual Engine: ComfyUI with {checkpoint}"
        if use_comfy
        else "Visual Engine: Kinetic Motion (Offline)"
    )
    checkpoint_label = f"Best detected: {checkpoint}" if checkpoint else "Best detected: Not found"
    llm_label = f"Best detected: {llm_name}" if llm_name else "Best detected: Not found"
    voice_field = f"Best local voice: {voice_label}" if best_voice else "Best local voice: silent fallback"
    lora_label = (
        f"Best detected: {best_lora['name']}"
        if best_lora
        else ("Best detected: none" if (catalog.get("loras") or []) else "Best detected: Not found")
    )
    clip_label = f"Best detected: {clip_name}" if clip_name else "Best detected: Not found"
    vae_label = f"Best detected: {vae_name}" if vae_name else "Best detected: Not found"

    why = _why_this(
        tone=tone_key,
        duration=duration,
        use_comfy=use_comfy,
        connected=connected,
        checkpoint=checkpoint,
        visual=best_visual,
        llm_name=llm_name,
        voice_label=voice_label if best_voice else None,
        vram=vram,
        gpu_name=gpu.name if gpu else None,
        pairing_note=pairing_note,
        lora=best_lora["name"] if best_lora else None,
    )
    summary = {
        "stack": visual_label.replace("Visual Engine: ", ""),
        "checkpoint": checkpoint,
        "lora": best_lora["name"] if best_lora else None,
        "clip": clip_name,
        "vae": vae_name,
        "llm": llm_name,
        "voice": voice_label if best_voice else "Silent fallback",
        "music_mood": music,
        "estimated_vram_gb": estimated_vram or None,
        "vram_known": bool(vram),
        "hardware_vram_gb": round(vram, 2) if vram else None,
    }
    return {
        "ok": True,
        "tone": tone_key,
        "duration_seconds": duration,
        "visual_style": visual_style or None,
        "hardware_summary": _hardware_summary(snapshot, gpu, vram),
        "comfyui_connected": connected,
        "llm_available": bool(probe.get("ok") and (probe.get("models") or [])),
        "inventories": {
            "checkpoints": _model_names(catalog.get("checkpoints")),
            "diffusion_models": _model_names(catalog.get("diffusion_models")),
            "loras": list(catalog.get("loras") or []),
            "vaes": list(catalog.get("vaes") or []),
            "text_encoders": list(catalog.get("text_encoders") or catalog.get("clips") or []),
            "llm_models": [str(name) for name in (probe.get("models") or []) if name],
            "voices": voice_rows,
        },
        "ranked": {
            "visual": visual_ranked,
            "llm": llm_ranked,
            "voices": voice_ranked,
            "loras": lora_ranked,
        },
        "recommended": {
            "visual_engine": visual_engine,
            "comfyui_model": checkpoint or "__not_found__",
            "comfyui_lora": best_lora["name"] if best_lora else ("__none__" if (catalog.get("loras") or []) else "__not_found__"),
            "comfyui_clip": clip_name or "__not_found__",
            "comfyui_vae": vae_name or "__not_found__",
            "llm_model": llm_name or "__not_found__",
            "voice": voice_id,
            "music_mood": music,
        },
        "labels": {
            "visual": visual_label,
            "checkpoint": checkpoint_label,
            "lora": lora_label,
            "clip": clip_label,
            "vae": vae_label,
            "llm": llm_label,
            "voice": voice_field,
        },
        "statuses": statuses,
        "why": why,
        "summary": summary,
        "status_bar": _status_bar(visual_engine, checkpoint, llm_name, voice_label if best_voice else None),
    }


def _safe_comfy_catalog() -> dict[str, Any]:
    try:
        return scan_comfy_assets()
    except Exception:  # noqa: BLE001 - detection still returns fallbacks
        return {"connected": False, "checkpoints": [], "diffusion_models": [], "loras": [], "vaes": [], "text_encoders": []}


def _safe_llm_probe(settings: Settings | None) -> dict[str, Any]:
    if settings is None:
        return {"ok": False, "models": []}
    try:
        return probe_server(settings)
    except Exception:  # noqa: BLE001
        return {"ok": False, "models": []}


def _normalize_voices(
    voices: list[VoiceInfo] | list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    if voices is None:
        _engines, listed, _note = tts_capabilities()
        voices = listed
    rows: list[dict[str, Any]] = []
    for item in voices:
        if isinstance(item, VoiceInfo):
            payload = item.model_dump()
        elif isinstance(item, dict):
            payload = item
        else:
            continue
        voice_id = str(payload.get("id") or "")
        if not voice_id or voice_id == "auto":
            continue
        engine = str(payload.get("engine") or "")
        name = str(payload.get("name") or voice_id)
        rows.append(
            {
                "id": voice_id if engine != "edge-tts" else f"edge-tts:{voice_id}",
                "name": name,
                "engine": engine,
                "local": bool(payload.get("local", True)),
                "label": _voice_label(engine, name),
            }
        )
    if not rows:
        rows.append(
            {
                "id": "silent",
                "name": "Silent fallback",
                "engine": "silent_fallback",
                "local": True,
                "label": "silent fallback",
            }
        )
    return rows


def _voice_label(engine: str, name: str) -> str:
    engine_name = {
        "piper": "Piper",
        "native": "System",
        "edge-tts": "Edge TTS",
        "silent_fallback": "Silent",
    }.get(engine, engine or "Voice")
    if engine == "native" and "espeak" not in name.lower():
        engine_name = "espeak-ng" if "english" in name.lower() or name.lower().startswith("en") else "System"
    return f"{engine_name} · {name}"


def _rank_visual_models(
    catalog: dict[str, Any],
    *,
    tone: str,
    duration: int,
    vram: float,
    style: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for kind, group in (("checkpoint", "checkpoints"), ("unet", "diffusion_models")):
        for item in catalog.get(group) or []:
            name = item.get("name") if isinstance(item, dict) else str(item)
            if not name:
                continue
            family = (item.get("family") if isinstance(item, dict) else None) or infer_family(name)
            score, reasons = _score_visual(name, family, tone=tone, duration=duration, vram=vram, style=style)
            rows.append(
                {
                    "name": name,
                    "family": family,
                    "kind": kind,
                    "score": round(score, 3),
                    "vram_gb": _visual_vram(name, family),
                    "reasons": reasons,
                }
            )
    rows.sort(key=lambda row: (-float(row["score"]), str(row["name"])))
    return rows


def _score_visual(
    name: str,
    family: str,
    *,
    tone: str,
    duration: int,
    vram: float,
    style: str,
) -> tuple[float, list[str]]:
    lowered = name.lower()
    reasons: list[str] = []
    quality = QUALITY_BY_FAMILY.get(family, 3.0)
    score = quality
    reasons.append(f"{family} quality {quality:.1f}")
    speed_hit = any(token in lowered for token in SPEED_TOKENS)
    speed_weight = 1.8 if duration <= 25 else 1.2 if duration <= 35 else 0.8
    if speed_hit:
        score += speed_weight
        reasons.append("fast sampler for short reels")
    else:
        score += 0.3
    tone_tokens = TONE_VISUAL_TOKENS.get(tone, ())
    if any(token in lowered for token in tone_tokens) or (style and any(token in lowered for token in style.split() if len(token) > 3)):
        score += 1.3
        reasons.append(f"matches {tone} tone")
    if tone in {"calm", "storytelling"} and any(token in lowered for token in PHOTOREAL_TOKENS):
        score += 0.6
    if tone in {"energetic", "bold"} and any(token in lowered for token in STYLIZED_TOKENS):
        score += 0.4
    if family == "SD 1.5":
        score += 0.4
        reasons.append("native 9:16 crop from SD 1.5 stills")
    else:
        score += 1.0
        reasons.append("supports 9:16 reel frames")
    if any(token in lowered for token in PORTRAIT_TOKENS):
        score += 0.5
        reasons.append("portrait / reel tuned")
    needed = _visual_vram(name, family)
    if vram:
        if needed <= vram * 0.95:
            score += 1.4
            reasons.append(f"fits {vram:.0f} GB VRAM")
        elif needed <= vram * 1.15:
            score += 0.2
            reasons.append("tight VRAM fit")
        else:
            score -= 2.5
            reasons.append("likely exceeds detected VRAM")
    elif duration <= 30:
        score += 0.4 if needed <= 8 else -0.2
        reasons.append("VRAM unknown; prefer a lighter short-reel model")
    return score, reasons


def _visual_vram(name: str, family: str) -> float:
    lowered = name.lower()
    base = VRAM_BY_FAMILY.get(family, 6.0)
    if "fp8" in lowered or "gguf" in lowered or "q4" in lowered or "q5" in lowered:
        return max(3.0, base - 3.0)
    if "lightning" in lowered or "turbo" in lowered or "schnell" in lowered:
        return max(4.0, base - 1.0)
    return base


def _rank_llm_models(
    probe: dict[str, Any],
    *,
    vram: float,
    ram: float,
    duration: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in probe.get("models") or []:
        name = str(raw)
        if not name:
            continue
        score, reasons, needed = _score_llm(name, vram=vram, ram=ram, duration=duration)
        rows.append({"name": name, "score": round(score, 3), "vram_gb": needed, "reasons": reasons})
    rows.sort(key=lambda row: (-float(row["score"]), str(row["name"])))
    return rows


def _score_llm(name: str, *, vram: float, ram: float, duration: int) -> tuple[float, list[str], float]:
    lowered = name.lower()
    reasons: list[str] = []
    params = _param_billions(lowered)
    needed = _llm_vram(params)
    score = 2.0
    if any(token in lowered for token in ("instruct", "chat", "it")):
        score += 1.1
        reasons.append("instruct / chat tune")
    for token, bonus in LLM_FAMILY_BONUS:
        if token in lowered:
            score += bonus
            reasons.append(f"{token} prompt writing")
            break
    if "coder" in lowered:
        score -= 0.4
    quality = min(params, 14.0) / 4.0 if params else 1.0
    score += quality
    reasons.append(f"about {params:.0f}B" if params else "size unknown")
    speed = 1.4 if duration <= 25 else 1.0
    if params and params <= 8:
        score += speed
        reasons.append("fast enough for reel prompt expansion")
    elif params and params >= 32:
        score -= 0.6
    if vram:
        if needed <= vram * 0.95:
            score += 1.3
            reasons.append(f"fits {vram:.0f} GB VRAM")
        elif needed <= max(vram, ram * 0.5):
            score += 0.2
            reasons.append("hybrid RAM fit")
        else:
            score -= 2.0
            reasons.append("large for this machine")
    elif ram and needed > ram * 0.6:
        score -= 1.0
    return score, reasons, needed


def _param_billions(name: str) -> float:
    match = _SIZE_RE.search(name.replace(":", " "))
    if match:
        return float(match.group(1))
    if "mini" in name or "small" in name:
        return 3.0
    return 7.0


def _llm_vram(params: float) -> float:
    if params <= 0:
        return 5.0
    return round(params * 0.7 + 1.2, 1)


def _rank_voices(voices: list[dict[str, Any]], *, tone: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    tokens = TONE_VOICE_TOKENS.get(tone, ())
    for item in voices:
        engine = str(item.get("engine") or "")
        name = str(item.get("name") or "")
        voice_id = str(item.get("id") or "")
        haystack = f"{voice_id} {name} {engine}".lower()
        score = 1.0
        reasons: list[str] = []
        if engine == "silent_fallback" or voice_id == "silent":
            score = 0.1
            reasons.append("silent fallback")
        elif not item.get("local", True) or engine == "edge-tts":
            score = 1.4
            reasons.append("online voice, used only if no local engine exists")
        elif engine == "piper":
            score = 5.0
            reasons.append("local Piper neural voice")
            if "high" in haystack:
                score += 0.8
                reasons.append("high quality Piper")
        elif engine == "native":
            score = 3.2
            reasons.append("system TTS engine")
        if any(token in haystack for token in tokens):
            score += 1.2
            reasons.append(f"matches {tone} tone")
        if "en" in haystack or "english" in haystack:
            score += 0.4
        rows.append({**item, "score": round(score, 3), "reasons": reasons})
    rows.sort(key=lambda row: (-float(row["score"]), str(row.get("name") or "")))
    local = [row for row in rows if row.get("local") and row.get("engine") != "silent_fallback"]
    return local or rows


def _rank_loras(loras: list[Any], *, tone: str, style: str) -> list[dict[str, Any]]:
    tokens = TONE_VISUAL_TOKENS.get(tone, ()) + tuple(part for part in style.split() if len(part) > 3)
    rows: list[dict[str, Any]] = []
    for item in loras:
        name = item.get("name") if isinstance(item, dict) else str(item)
        if not name:
            continue
        lowered = name.lower()
        score = 0.2
        reasons = ["installed LoRA"]
        hits = [token for token in tokens if token in lowered]
        if hits:
            score += 1.0 + 0.2 * len(hits)
            reasons.append("tone / style match")
        if any(token in lowered for token in SPEED_TOKENS):
            score += 0.4
        rows.append({"name": name, "score": round(score, 3), "reasons": reasons})
    rows.sort(key=lambda row: (-float(row["score"]), str(row["name"])))
    return rows


def _companions_for(
    catalog: dict[str, Any],
    checkpoint: str | None,
    family: str,
    kind: str,
) -> tuple[str | None, str | None, str]:
    if not checkpoint:
        return None, None, ""
    if kind != "unet":
        return None, None, "Checkpoint models include their own CLIP and VAE."
    pairing = describe_unet_pairing(
        family=family or infer_family(checkpoint),
        vaes=list(catalog.get("vaes") or []),
        clips=list(catalog.get("text_encoders") or catalog.get("clips") or []),
    )
    clip = pairing.get("clip")
    vae = pairing.get("vae")
    note = pairing.get("error") or f"Paired {clip or 'CLIP'} and VAE {vae or 'none'}."
    return (str(clip) if clip else None, str(vae) if vae else None, str(note))


def _first_name(items: list[Any] | None) -> str | None:
    names = _model_names(items)
    return names[0] if names else None


def _model_names(items: list[Any] | None) -> list[str]:
    names: list[str] = []
    for item in items or []:
        name = item.get("name") if isinstance(item, dict) else str(item)
        if name:
            names.append(str(name))
    return names


def _why_this(
    *,
    tone: str,
    duration: int,
    use_comfy: bool,
    connected: bool,
    checkpoint: str | None,
    visual: dict[str, Any] | None,
    llm_name: str | None,
    voice_label: str | None,
    vram: float,
    gpu_name: str | None,
    pairing_note: str,
    lora: str | None,
) -> str:
    bits: list[str] = []
    if use_comfy and checkpoint:
        bits.append(
            f"{checkpoint} ranked highest for {duration}s {tone} 9:16 reels"
            + (f" on {gpu_name}" if gpu_name else "")
            + "."
        )
        if visual and visual.get("reasons"):
            bits.append("Reasons: " + ", ".join(visual["reasons"][:3]) + ".")
    elif connected:
        bits.append("ComfyUI is running but no checkpoint ranked as usable, so Kinetic Motion stays the fallback.")
    else:
        bits.append("ComfyUI is offline and no live checkpoint can render, so Kinetic Motion is the 9:16 fallback.")
    if llm_name:
        bits.append(f"{llm_name} is the best detected local LLM for prompt expansion.")
    else:
        bits.append("No local LLM is reachable, so planning stays on the heuristic splitter.")
    if voice_label:
        bits.append(f"{voice_label} is the best local voice for this tone.")
    else:
        bits.append("No local voice engine was found, so a timed silent track is the fallback.")
    if lora:
        bits.append(f"LoRA {lora} matches the current tone or style.")
    if pairing_note:
        bits.append(pairing_note)
    if vram:
        bits.append(f"Detected VRAM budget is {vram:.0f} GB.")
    else:
        bits.append("VRAM was not detectable on this machine.")
    return " ".join(bits)


def _status_bar(
    visual_engine: str,
    checkpoint: str | None,
    llm_name: str | None,
    voice_label: str | None,
) -> str:
    visual = f"ComfyUI · {checkpoint}" if visual_engine == "comfyui" and checkpoint else "Kinetic"
    llm = llm_name or "No LLM"
    voice = voice_label or "Silent"
    return f"{visual} · {llm} · {voice}"


def _hardware_summary(hardware: HardwareInfo, gpu: Any, vram: float) -> str:
    gpu_bit = f"{gpu.name} ({vram:.0f} GB)" if gpu and vram else "CPU only"
    return f"{gpu_bit} · {hardware.ram_total_gb:.0f} GB RAM · {hardware.cpu_name}"
