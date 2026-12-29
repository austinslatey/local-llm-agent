"""Pluggable local-first text-to-speech engines for reel voiceovers."""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any, Protocol

from local_agent.reels.models import EngineInfo, ReelPlan, VoiceInfo
from local_agent.reels.planner import realign_plan_to_audio
from local_agent.reels.recommendations import (
    find_piper_binary,
    installed_piper_models,
)

CREATE_NO_WINDOW = 0x08000000
DEFAULT_SAMPLE_RATE = 22050
PIPER_MODEL_ENV = "PIPER_VOICE_MODEL"


class TTSEngine(Protocol):
    id: str
    name: str
    local: bool

    def available(self) -> bool: ...

    def note(self) -> str: ...

    def voices(self) -> list[VoiceInfo]: ...

    def synthesize(self, text: str, output_path: Path, voice: str) -> Path: ...


class PiperTTSEngine:
    id = "piper"
    name = "Piper TTS"
    local = True

    def available(self) -> bool:
        return find_piper_binary() is not None and _piper_model() is not None

    def note(self) -> str:
        if find_piper_binary() is None:
            return "Install a Piper neural voice from Voices & Visual Models, or put `piper` on PATH."
        if _piper_model() is None:
            return "Install a local Piper .onnx voice from Voices & Visual Models."
        return "Offline neural TTS via the Piper CLI."

    def voices(self) -> list[VoiceInfo]:
        voices: list[VoiceInfo] = []
        for model in installed_piper_models():
            voices.append(
                VoiceInfo(
                    id=f"piper:{model.stem}",
                    name=f"{model.stem} · Piper",
                    engine=self.id,
                    local=True,
                )
            )
        if voices:
            return voices
        model = _piper_model()
        if not model:
            return []
        return [VoiceInfo(id=f"piper:{model.stem}", name=f"{model.stem} · Piper", engine=self.id, local=True)]

    def synthesize(self, text: str, output_path: Path, voice: str) -> Path:
        binary = find_piper_binary()
        model = _piper_model(voice)
        if not binary or model is None:
            raise RuntimeError("Piper is not available.")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        completed = subprocess.run(
            [binary, "--model", str(model), "--output_file", str(output_path)],
            input=text.encode("utf-8"),
            capture_output=True,
            check=False,
            **_subprocess_kwargs(),
        )
        if completed.returncode != 0 or not output_path.is_file():
            detail = (completed.stderr or completed.stdout or b"").decode("utf-8", "replace").strip()
            raise RuntimeError(detail or "Piper failed to synthesize speech.")
        return output_path


class NativeOSTTSEngine:
    id = "native"
    name = "System voice"
    local = True

    def available(self) -> bool:
        return _native_backend() is not None

    def note(self) -> str:
        backend = _native_backend()
        if backend == "sapi":
            return "Offline Windows SAPI voice via PowerShell System.Speech."
        if backend == "say":
            return "Offline macOS `say` voice."
        if backend == "espeak":
            return "Offline espeak-ng voice."
        if backend == "pyttsx3":
            return "Offline pyttsx3 voice."
        return "No native OS speech engine was detected."

    def voices(self) -> list[VoiceInfo]:
        backend = _native_backend() or "native"
        if backend == "sapi":
            installed = _list_sapi_voices()
            if installed:
                return [
                    VoiceInfo(id=f"sapi:{name}", name=name, engine=self.id, local=True)
                    for name in installed
                ]
        if backend == "say":
            installed = _list_macos_voices()
            if installed:
                return [
                    VoiceInfo(id=f"say:{name}", name=name, engine=self.id, local=True)
                    for name in installed
                ]
        if backend == "espeak":
            installed = _list_espeak_voices()
            if installed:
                return [
                    VoiceInfo(id=f"native:{voice_id}", name=name, engine=self.id, local=True)
                    for voice_id, name in installed
                ]
        labels = {
            "sapi": "Windows SAPI",
            "say": "macOS say",
            "espeak": "espeak-ng",
            "pyttsx3": "pyttsx3",
        }
        return [VoiceInfo(id=backend, name=labels.get(backend, "System voice"), engine=self.id, local=True)]

    def synthesize(self, text: str, output_path: Path, voice: str) -> Path:
        backend = _native_backend()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if backend == "sapi":
            _sapi_speak(text, output_path, voice)
        elif backend == "say":
            _macos_say(text, output_path, voice)
        elif backend == "espeak":
            _espeak_speak(text, output_path, voice)
        elif backend == "pyttsx3":
            _pyttsx3_speak(text, output_path, voice)
        else:
            raise RuntimeError("No native TTS backend is available.")
        if not output_path.is_file():
            raise RuntimeError("Native TTS did not write a WAV file.")
        return output_path


class EdgeTTSEngine:
    id = "edge-tts"
    name = "Edge TTS · Online · Free"
    local = False

    def available(self) -> bool:
        try:
            import edge_tts  # noqa: F401
        except ImportError:
            return False
        return True

    def note(self) -> str:
        if self.available():
            return "Online · Free. Used only when you select this voice engine."
        return "Optional: pip install edge-tts. Online · Free."

    def voices(self) -> list[VoiceInfo]:
        return [
            VoiceInfo(id="en-US-JennyNeural", name="Jenny (Online · Free)", engine=self.id, local=False),
            VoiceInfo(id="en-US-GuyNeural", name="Guy (Online · Free)", engine=self.id, local=False),
        ]

    def synthesize(self, text: str, output_path: Path, voice: str) -> Path:
        try:
            import asyncio

            import edge_tts
        except ImportError as exc:
            raise RuntimeError("edge-tts is not installed.") from exc
        chosen = voice if voice and voice not in {"auto", self.id} else "en-US-JennyNeural"
        mp3_path = output_path.with_suffix(".mp3")
        communicate = edge_tts.Communicate(text, chosen)

        async def _save() -> None:
            await communicate.save(str(mp3_path))

        asyncio.run(_save())
        _convert_to_wav(mp3_path, output_path)
        mp3_path.unlink(missing_ok=True)
        return output_path


class SilentTTSEngine:
    id = "silent_fallback"
    name = "Timed silent track"
    local = True

    def available(self) -> bool:
        return True

    def note(self) -> str:
        return "No speech engine found. Renders a timed silent WAV so captions and video still export."

    def voices(self) -> list[VoiceInfo]:
        return [VoiceInfo(id="silent", name="Silent fallback", engine=self.id, local=True)]

    def synthesize(self, text: str, output_path: Path, voice: str) -> Path:
        words = max(1, len((text or "").split()))
        duration = max(0.8, words / 2.6)
        write_silent_wav(output_path, duration)
        return output_path


ENGINE_TYPES = (PiperTTSEngine, NativeOSTTSEngine, EdgeTTSEngine, SilentTTSEngine)


def list_tts_engines() -> list[TTSEngine]:
    return [cls() for cls in ENGINE_TYPES]


def tts_capabilities() -> tuple[list[EngineInfo], list[VoiceInfo], str | None]:
    engines = list_tts_engines()
    infos = [
        EngineInfo(id=engine.id, name=engine.name, local=engine.local, available=engine.available(), note=engine.note())
        for engine in engines
    ]
    voices: list[VoiceInfo] = [VoiceInfo(id="auto", name="Auto (local first)", engine="auto", local=True)]
    for engine in engines:
        if engine.available() and engine.id != "silent_fallback":
            voices.extend(engine.voices())
    note = None
    if not any(engine.available() and engine.id != "silent_fallback" for engine in engines):
        note = SilentTTSEngine().note()
    return infos, voices, note


def select_tts_engine(voice: str = "auto") -> TTSEngine:
    requested = (voice or "auto").strip()
    engines = {engine.id: engine for engine in list_tts_engines()}
    if requested in engines and engines[requested].available():
        return engines[requested]
    if requested.startswith("edge-tts:") or requested in {"en-US-JennyNeural", "en-US-GuyNeural"}:
        edge = engines["edge-tts"]
        if edge.available():
            return edge
    if requested.startswith("piper:"):
        piper = engines["piper"]
        if piper.available():
            return piper
    if requested.startswith(("sapi:", "say:", "native:", "espeak:")) or requested in {"sapi", "say", "native", "espeak"}:
        native = engines["native"]
        if native.available():
            return native
    for engine in list_tts_engines():
        if engine.id == "edge-tts":
            continue
        if engine.available():
            return engine
    return SilentTTSEngine()


def synthesize_plan(
    plan: ReelPlan,
    output_dir: Path,
    *,
    voice: str = "auto",
    engine: TTSEngine | None = None,
) -> tuple[ReelPlan, Path, str, str | None]:
    """Synthesize per-segment WAVs, fit them to the target duration, and realign captions."""
    chosen = engine or select_tts_engine(voice)
    output_dir.mkdir(parents=True, exist_ok=True)
    clip_paths: list[Path] = []
    durations: list[float] = []
    resolved_voice = _resolve_voice(voice, chosen)
    for segment in plan.segments:
        clip = output_dir / f"voice_{segment.index:02d}.wav"
        chosen.synthesize(segment.text, clip, resolved_voice)
        clip_paths.append(clip)
        durations.append(wav_duration(clip))
    fitted_paths = _fit_segment_clips(clip_paths, durations, plan)
    fitted_durations = [wav_duration(path) for path in fitted_paths]
    combined = output_dir / "voiceover.wav"
    concat_wavs(fitted_paths, combined)
    fit_wav_duration(combined, float(plan.target_duration))
    aligned = realign_plan_to_audio(plan, fitted_durations, float(plan.target_duration))
    note = None
    if chosen.id == "silent_fallback":
        note = chosen.note()
    elif chosen.id == "edge-tts":
        note = "Voiceover used Edge TTS (Online · Free)."
    return aligned, combined, chosen.id, note


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as handle:
        frames = handle.getnframes()
        rate = handle.getframerate() or DEFAULT_SAMPLE_RATE
        return frames / float(rate)


def write_silent_wav(path: Path, duration: float, *, sample_rate: int = DEFAULT_SAMPLE_RATE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = max(1, int(round(duration * sample_rate)))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(b"\x00\x00" * frames)
    return path


def concat_wavs(paths: list[Path], output_path: Path) -> Path:
    if not paths:
        raise ValueError("No WAV clips to concatenate.")
    params = None
    frames = bytearray()
    for path in paths:
        with wave.open(str(path), "rb") as handle:
            current = handle.getparams()
            if params is None:
                params = current
            frames.extend(_as_mono16(handle.readframes(handle.getnframes()), current))
    assert params is not None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(params.framerate or DEFAULT_SAMPLE_RATE)
        handle.writeframes(bytes(frames))
    return output_path


def fit_wav_duration(path: Path, duration: float) -> Path:
    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate() or DEFAULT_SAMPLE_RATE
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        audio = handle.readframes(handle.getnframes())
    target_frames = max(1, int(round(duration * rate)))
    frame_size = channels * width
    current_frames = len(audio) // frame_size if frame_size else 0
    if current_frames > target_frames:
        audio = audio[: target_frames * frame_size]
    elif current_frames < target_frames:
        audio += b"\x00" * ((target_frames - current_frames) * frame_size)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(width)
        handle.setframerate(rate)
        handle.writeframes(audio)
    return path


def _fit_segment_clips(paths: list[Path], durations: list[float], plan: ReelPlan) -> list[Path]:
    fitted: list[Path] = []
    for path, measured, segment in zip(paths, durations, plan.segments, strict=True):
        target = max(0.4, segment.end_sec - segment.start_sec)
        dest = path.with_name(path.stem + "_fit.wav")
        shutil.copyfile(path, dest)
        if measured > target * 1.08:
            _speed_or_trim(dest, measured, target)
        fit_wav_duration(dest, target)
        fitted.append(dest)
    return fitted


def _speed_or_trim(path: Path, measured: float, target: float) -> None:
    ratio = measured / target if target else 1.0
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg and 1.08 < ratio <= 2.0:
        sped = path.with_suffix(".sped.wav")
        completed = subprocess.run(
            [ffmpeg, "-y", "-i", str(path), "-filter:a", f"atempo={ratio:.4f}", str(sped)],
            capture_output=True,
            check=False,
            **_subprocess_kwargs(),
        )
        if completed.returncode == 0 and sped.is_file():
            sped.replace(path)
            return
    fit_wav_duration(path, target)


def _as_mono16(raw: bytes, params: Any) -> bytes:
    width = params.sampwidth
    channels = params.nchannels
    if width == 2 and channels == 1:
        return raw
    samples: list[int] = []
    frame_size = width * channels
    for offset in range(0, len(raw) - frame_size + 1, frame_size):
        total = 0
        for channel in range(channels):
            start = offset + channel * width
            chunk = raw[start : start + width]
            if width == 1:
                total += chunk[0] - 128
            elif width == 2:
                total += struct.unpack_from("<h", chunk)[0]
            elif width == 4:
                total += int(struct.unpack_from("<i", chunk)[0] / 65536)
        mixed = int(total / max(1, channels))
        mixed = max(-32768, min(32767, mixed))
        samples.append(mixed)
    return struct.pack("<" + "h" * len(samples), *samples)


def _native_backend() -> str | None:
    if sys.platform == "win32":
        return "sapi"
    if sys.platform == "darwin" and shutil.which("say"):
        return "say"
    if shutil.which("espeak-ng") or shutil.which("espeak"):
        return "espeak"
    try:
        import pyttsx3  # noqa: F401
    except ImportError:
        return None
    return "pyttsx3"


def _piper_model(voice: str | None = None) -> Path | None:
    requested = (voice or "").strip()
    if requested.startswith("piper:"):
        requested = requested.split(":", 1)[1]
    models = installed_piper_models()
    if requested and requested not in {"auto", "piper"}:
        for path in models:
            if path.stem == requested or path.name == requested or str(path) == requested:
                return path
        candidate = Path(requested).expanduser()
        if candidate.is_file():
            return candidate
    if models:
        return models[0]
    env = (os.getenv(PIPER_MODEL_ENV) or "").strip()
    if env:
        path = Path(env).expanduser()
        if path.is_file():
            return path
    return None


def _resolve_voice(voice: str, engine: TTSEngine) -> str:
    cleaned = (voice or "auto").strip()
    if cleaned in {"", "auto", engine.id}:
        voices = engine.voices()
        cleaned = voices[0].id if voices else "auto"
    if cleaned.startswith("edge-tts:"):
        return cleaned.split(":", 1)[1]
    if cleaned.startswith(("piper:", "sapi:", "say:", "native:", "espeak:")):
        return cleaned.split(":", 1)[1]
    return cleaned


def _sapi_speak(text: str, output_path: Path, voice: str) -> None:
    """Speak through Windows SAPI without putting script text on the PowerShell command line."""
    selected = voice.split(":", 1)[1] if voice.startswith("sapi:") else voice
    env = os.environ.copy()
    env["LOCAL_AGENT_SAPI_TEXT"] = text or ""
    env["LOCAL_AGENT_SAPI_WAV"] = str(output_path)
    env["LOCAL_AGENT_SAPI_VOICE"] = (
        selected if selected and selected not in {"auto", "sapi", "native"} else ""
    )
    # Keep user text, apostrophes, and paths out of -Command so PowerShell cannot
    # treat contractions such as "That's" as the end of a quoted string.
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "if ($env:LOCAL_AGENT_SAPI_VOICE) { $synth.SelectVoice($env:LOCAL_AGENT_SAPI_VOICE) }; "
        "$synth.SetOutputToWaveFile($env:LOCAL_AGENT_SAPI_WAV); "
        "$synth.Speak($env:LOCAL_AGENT_SAPI_TEXT); "
        "$synth.Dispose();"
    )
    kwargs = _subprocess_kwargs()
    kwargs["env"] = env
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        check=False,
        **kwargs,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or b"").decode("utf-8", "replace").strip()
        raise RuntimeError(detail or "Windows SAPI synthesis failed.")


def _macos_say(text: str, output_path: Path, voice: str) -> None:
    aiff = output_path.with_suffix(".aiff")
    command = ["say", "-o", str(aiff)]
    selected = voice.split(":", 1)[1] if voice.startswith("say:") else voice
    if selected and selected not in {"auto", "say", "native"}:
        command.extend(["-v", selected])
    command.append(text)
    completed = subprocess.run(command, capture_output=True, check=False, **_subprocess_kwargs())
    if completed.returncode != 0:
        raise RuntimeError("macOS say failed to synthesize speech.")
    _convert_to_wav(aiff, output_path)
    aiff.unlink(missing_ok=True)


def _espeak_speak(text: str, output_path: Path, voice: str) -> None:
    binary = shutil.which("espeak-ng") or shutil.which("espeak")
    if not binary:
        raise RuntimeError("espeak-ng is not installed.")
    selected = voice.split(":", 1)[1] if voice.startswith(("native:", "espeak:")) else voice
    command = [binary, "-w", str(output_path)]
    if selected and selected not in {"auto", "espeak", "native"}:
        command.extend(["-v", selected])
    command.append(text)
    completed = subprocess.run(command, capture_output=True, check=False, **_subprocess_kwargs())
    if completed.returncode != 0 or not output_path.is_file():
        raise RuntimeError("espeak-ng failed to synthesize speech.")


def _pyttsx3_speak(text: str, output_path: Path, voice: str) -> None:
    import pyttsx3

    engine = pyttsx3.init()
    if voice and voice not in {"auto", "pyttsx3", "native"}:
        engine.setProperty("voice", voice)
    engine.save_to_file(text, str(output_path))
    engine.runAndWait()
    engine.stop()


def _convert_to_wav(source: Path, dest: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        completed = subprocess.run(
            [ffmpeg, "-y", "-i", str(source), "-ac", "1", "-ar", str(DEFAULT_SAMPLE_RATE), str(dest)],
            capture_output=True,
            check=False,
            **_subprocess_kwargs(),
        )
        if completed.returncode == 0 and dest.is_file():
            return
    if sys.platform == "darwin" and shutil.which("afconvert"):
        completed = subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", "LEI16", str(source), str(dest)],
            capture_output=True,
            check=False,
        )
        if completed.returncode == 0 and dest.is_file():
            return
    raise RuntimeError(f"Could not convert {source.name} to WAV. Install FFmpeg.")


def _list_sapi_voices() -> list[str]:
    if sys.platform != "win32":
        return []
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$synth.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name }; "
        "$synth.Dispose();"
    )
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        check=False,
        **_subprocess_kwargs(),
    )
    if completed.returncode != 0:
        return []
    names: list[str] = []
    seen: set[str] = set()
    for raw in (completed.stdout or b"").decode("utf-8", "replace").splitlines():
        name = raw.strip()
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())
        names.append(name)
    return names


def _list_espeak_voices() -> list[tuple[str, str]]:
    binary = shutil.which("espeak-ng") or shutil.which("espeak")
    if not binary:
        return []
    completed = subprocess.run(
        [binary, "--voices"],
        capture_output=True,
        check=False,
        **_subprocess_kwargs(),
    )
    if completed.returncode != 0:
        return []
    voices: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw in (completed.stdout or b"").decode("utf-8", "replace").splitlines():
        line = raw.strip()
        if not line or line.lower().startswith("pty"):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        language = parts[1]
        voice_name = parts[3]
        if not language.lower().startswith("en"):
            continue
        if "mbrola" in language.lower() or "mbrola" in voice_name.lower() or language.lower().startswith("mb/"):
            continue
        key = language.lower()
        if key in seen:
            continue
        seen.add(key)
        voices.append((language, voice_name.replace("_", " ")))
    preferred = ("en-us", "en-gb", "en")
    voices.sort(key=lambda item: (preferred.index(item[0]) if item[0] in preferred else 50, item[0]))
    return voices[:16]


def _list_macos_voices() -> list[str]:
    if sys.platform != "darwin" or not shutil.which("say"):
        return []
    completed = subprocess.run(
        ["say", "-v", "?"],
        capture_output=True,
        check=False,
        **_subprocess_kwargs(),
    )
    if completed.returncode != 0:
        return []
    names: list[str] = []
    for raw in (completed.stdout or b"").decode("utf-8", "replace").splitlines():
        name = raw.split()[0].strip() if raw.strip() else ""
        if name:
            names.append(name)
    return names[:24]


def _subprocess_kwargs() -> dict[str, object]:
    kwargs: dict[str, object] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = CREATE_NO_WINDOW
    return kwargs
