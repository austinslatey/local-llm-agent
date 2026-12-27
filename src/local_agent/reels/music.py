"""Offline background music: user tracks first, otherwise procedural WAV beds."""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path

from local_agent.reels.tts import (
    CREATE_NO_WINDOW,
    DEFAULT_SAMPLE_RATE,
    fit_wav_duration,
    wav_duration,
)

MUSIC_RATE = 22050
MOOD_DIRS = ("upbeat", "lofi", "cinematic", "hype")


def resolve_music_track(
    mood: str,
    duration: float,
    output_path: Path,
    *,
    workspace: Path,
) -> Path | None:
    """Return a stereo WAV bed for the reel, or None when mood is none."""
    cleaned = (mood or "upbeat").strip().lower()
    if cleaned == "none":
        return None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    custom = _find_custom_track(workspace, cleaned)
    if custom is not None:
        converted = output_path
        _load_custom_track(custom, converted, duration)
        return converted
    write_procedural_track(cleaned, duration, output_path)
    return output_path


def write_procedural_track(mood: str, duration: float, output_path: Path) -> Path:
    """Synthesize a loopable stereo WAV using only the standard library."""
    spec = _mood_spec(mood)
    frames = max(1, int(round(duration * MUSIC_RATE)))
    samples = bytearray()
    two_pi = 2.0 * math.pi
    for index in range(frames):
        t = index / MUSIC_RATE
        beat = (t * spec["bpm"] / 60.0) % 1.0
        bar = int(t * spec["bpm"] / 60.0 / 4.0) % len(spec["chords"])
        chord = spec["chords"][bar]
        pad = 0.0
        for freq in chord:
            pad += math.sin(two_pi * freq * t) * 0.18
            pad += math.sin(two_pi * freq * 2.0 * t) * 0.04
        bass = math.sin(two_pi * spec["bass"][bar] * t) * (0.22 if beat < 0.18 else 0.08)
        hat = 0.0
        if spec["hats"] and (beat < 0.04 or 0.5 <= beat < 0.54):
            hat = ((index * 1103515245 + 12345) % 1000 / 500.0 - 1.0) * spec["hat_amp"]
        kick = 0.0
        if spec["kick"] and beat < 0.08:
            kick = math.sin(two_pi * (90 - beat * 400) * t) * (0.28 * (1.0 - beat / 0.08))
        noise = 0.0
        if spec["vinyl"]:
            noise = ((index * 214013 + 2531011) % 1000 / 500.0 - 1.0) * 0.015
        envelope = min(1.0, t / 0.08, max(0.0, (duration - t) / 0.12))
        mono = (pad + bass + hat + kick + noise) * envelope * spec["gain"]
        left = max(-0.95, min(0.95, mono * 0.96))
        right = max(-0.95, min(0.95, mono * 1.02 + hat * 0.04))
        samples.extend(struct.pack("<hh", int(left * 32767), int(right * 32767)))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(MUSIC_RATE)
        handle.writeframes(bytes(samples))
    return output_path


def _mood_spec(mood: str) -> dict:
    moods = {
        "upbeat": {
            "bpm": 118,
            "gain": 0.22,
            "hats": True,
            "hat_amp": 0.05,
            "kick": True,
            "vinyl": False,
            "chords": [(261.63, 329.63, 392.00), (220.00, 261.63, 329.63), (174.61, 220.00, 261.63), (196.00, 246.94, 293.66)],
            "bass": (65.41, 55.00, 43.65, 49.00),
        },
        "lofi": {
            "bpm": 82,
            "gain": 0.18,
            "hats": True,
            "hat_amp": 0.03,
            "kick": True,
            "vinyl": True,
            "chords": [(196.00, 246.94, 293.66), (174.61, 220.00, 261.63), (164.81, 196.00, 246.94), (146.83, 174.61, 220.00)],
            "bass": (49.00, 43.65, 41.20, 36.71),
        },
        "cinematic": {
            "bpm": 72,
            "gain": 0.2,
            "hats": False,
            "hat_amp": 0.0,
            "kick": False,
            "vinyl": False,
            "chords": [(130.81, 196.00, 246.94), (146.83, 174.61, 220.00), (110.00, 164.81, 196.00), (123.47, 155.56, 185.00)],
            "bass": (32.70, 36.71, 27.50, 30.87),
        },
        "hype": {
            "bpm": 140,
            "gain": 0.24,
            "hats": True,
            "hat_amp": 0.07,
            "kick": True,
            "vinyl": False,
            "chords": [(329.63, 392.00, 493.88), (293.66, 349.23, 440.00), (261.63, 329.63, 392.00), (246.94, 311.13, 369.99)],
            "bass": (82.41, 73.42, 65.41, 61.74),
        },
    }
    return moods.get(mood, moods["upbeat"])


def _find_custom_track(workspace: Path, mood: str) -> Path | None:
    folder = workspace / "reels" / "music" / mood
    if not folder.is_dir():
        return None
    tracks = sorted(
        [path for path in folder.iterdir() if path.suffix.lower() in {".wav", ".mp3"} and path.is_file()]
    )
    return tracks[0] if tracks else None


def _load_custom_track(source: Path, dest: Path, duration: float) -> None:
    wav_source = source
    tmp_wav = dest.with_name("custom_source.wav")
    if source.suffix.lower() != ".wav":
        _ffmpeg_to_wav(source, tmp_wav)
        wav_source = tmp_wav
    _loop_or_trim_wav(wav_source, dest, duration)
    if tmp_wav.exists() and tmp_wav != dest:
        tmp_wav.unlink(missing_ok=True)


def _loop_or_trim_wav(source: Path, dest: Path, duration: float) -> None:
    with wave.open(str(source), "rb") as handle:
        params = handle.getparams()
        audio = handle.readframes(handle.getnframes())
    frame_size = params.nchannels * params.sampwidth
    if frame_size <= 0 or not audio:
        write_procedural_track("upbeat", duration, dest)
        return
    target_bytes = int(round(duration * params.framerate)) * frame_size
    if len(audio) >= target_bytes:
        audio = audio[:target_bytes]
    else:
        repeats = (target_bytes // len(audio)) + 1
        audio = (audio * repeats)[:target_bytes]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dest), "wb") as handle:
        handle.setparams(params)
        handle.writeframes(audio)
    # Keep a predictable duration even if the source rate differs.
    if abs(wav_duration(dest) - duration) > 0.05 and params.framerate == DEFAULT_SAMPLE_RATE:
        fit_wav_duration(dest, duration)


def _ffmpeg_to_wav(source: Path, dest: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Custom MP3 music needs FFmpeg on PATH.")
    kwargs: dict[str, object] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = CREATE_NO_WINDOW
    completed = subprocess.run(
        [ffmpeg, "-y", "-i", str(source), "-ac", "2", "-ar", str(MUSIC_RATE), str(dest)],
        capture_output=True,
        check=False,
        **kwargs,
    )
    if completed.returncode != 0 or not dest.is_file():
        raise RuntimeError(f"Could not convert custom music track {source.name}.")
