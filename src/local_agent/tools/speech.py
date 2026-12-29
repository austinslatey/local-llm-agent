"""Expose existing reel TTS engines as an agent tool."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from local_agent.reels.tts import EdgeTTSEngine, NativeOSTTSEngine, PiperTTSEngine, SilentTTSEngine


def speak_text(text: str, output_path: Path, *, voice: str = "auto") -> dict[str, Any]:
    spoken = (text or "").strip()
    if not spoken:
        raise ValueError("TTS text must not be empty.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    engines = [PiperTTSEngine(), NativeOSTTSEngine(), EdgeTTSEngine(), SilentTTSEngine()]
    last_error = "No TTS engine available."
    for engine in engines:
        if not engine.available() and engine.id != "silent_fallback":
            continue
        try:
            chosen = voice if voice != "auto" else (engine.voices()[0].id if engine.voices() else "auto")
            path = engine.synthesize(spoken, output_path, chosen)
            return {
                "ok": True,
                "engine": engine.id,
                "path": str(path),
                "local": engine.local,
            }
        except Exception as exc:  # noqa: BLE001 - try the next local engine
            last_error = str(exc)
            continue
    return {"ok": False, "error": last_error}
