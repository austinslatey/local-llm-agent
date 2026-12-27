"""Hardware-matched local voice and visual model recommendations for Reels."""

from __future__ import annotations

import os
import platform
import shutil
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from local_agent.config import user_data_dir
from local_agent.hardware import HardwareInfo, detect_hardware, effective_vram_gb, primary_gpu

HF_VOICES = "https://huggingface.co/rhasspy/piper-voices/resolve/main"
PIPER_RELEASE = "https://github.com/rhasspy/piper/releases/download/2023.11.14-2"
DOWNLOAD_TIMEOUT = httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0)


@dataclass(frozen=True, slots=True)
class PiperVoiceSpec:
    id: str
    name: str
    gender_style: str
    size_mb: int
    hf_dir: str
    quality: str

    @property
    def onnx_url(self) -> str:
        return f"{HF_VOICES}/{self.hf_dir}/{self.id}.onnx"

    @property
    def json_url(self) -> str:
        return f"{HF_VOICES}/{self.hf_dir}/{self.id}.onnx.json"


@dataclass(frozen=True, slots=True)
class VisualModelSpec:
    id: str
    name: str
    family: str
    vram_gb: float
    speed: str
    quality: str
    min_vram_gb: float
    max_vram_gb: float | None
    download_url: str
    folder_hint: str
    match_tokens: tuple[str, ...]
    notes: str


PIPER_VOICES: tuple[PiperVoiceSpec, ...] = (
    PiperVoiceSpec("en_US-lessac-medium", "Lessac · Warm Female", "Warm female", 63, "en/en_US/lessac/medium", "medium"),
    PiperVoiceSpec("en_US-ryan-high", "Ryan · Deep Male (High)", "Deep male", 121, "en/en_US/ryan/high", "high"),
    PiperVoiceSpec("en_US-ryan-medium", "Ryan · Deep Male", "Deep male", 63, "en/en_US/ryan/medium", "medium"),
    PiperVoiceSpec("en_US-amy-medium", "Amy · Crisp Female", "Crisp female", 63, "en/en_US/amy/medium", "medium"),
    PiperVoiceSpec("en_US-joe-medium", "Joe · Conversational Male", "Conversational male", 63, "en/en_US/joe/medium", "medium"),
    PiperVoiceSpec("en_GB-alan-medium", "Alan · British Male", "British male", 63, "en/en_GB/alan/medium", "medium"),
    PiperVoiceSpec("en_GB-alba-medium", "Alba · Scottish Female", "Scottish female", 63, "en/en_GB/alba/medium", "medium"),
)

VISUAL_MODELS: tuple[VisualModelSpec, ...] = (
    VisualModelSpec(
        id="flux-schnell",
        name="Flux.1-schnell (FP8 / GGUF)",
        family="Flux",
        vram_gb=12.0,
        speed="Fast · 4 steps",
        quality="High",
        min_vram_gb=12.0,
        max_vram_gb=None,
        download_url="https://huggingface.co/city96/FLUX.1-schnell-gguf",
        folder_hint="ComfyUI/models/unet or models/diffusion_models (GGUF) plus CLIP/VAE as required.",
        match_tokens=("flux", "schnell"),
        notes="4-step 9:16 frames. Best on 12 GB+ cards such as an RTX 4070.",
    ),
    VisualModelSpec(
        id="sdxl-turbo",
        name="SDXL Turbo / SDXL Lightning (4-step)",
        family="SDXL",
        vram_gb=8.0,
        speed="Ultra-fast · 4 steps",
        quality="Crisp",
        min_vram_gb=8.0,
        max_vram_gb=None,
        download_url="https://huggingface.co/stabilityai/sdxl-turbo",
        folder_hint="ComfyUI/models/checkpoints",
        match_tokens=("sdxl", "turbo", "lightning"),
        notes="Ultra-fast crisp 9:16 stills for Reels beats.",
    ),
    VisualModelSpec(
        id="realvisxl-lightning",
        name="RealVisXL V4.0 Lightning",
        family="SDXL",
        vram_gb=8.0,
        speed="Fast · Lightning",
        quality="Photoreal",
        min_vram_gb=8.0,
        max_vram_gb=None,
        download_url="https://civitai.com/models/139562/realvisxl-v40",
        folder_hint="ComfyUI/models/checkpoints",
        match_tokens=("realvis",),
        notes="Photorealistic Reels frames when a Lightning/Turbo SDXL checkpoint is installed.",
    ),
    VisualModelSpec(
        id="sdxl-lightning-fp16",
        name="SDXL Lightning (FP16)",
        family="SDXL",
        vram_gb=7.0,
        speed="Fast · 4 steps",
        quality="High",
        min_vram_gb=6.0,
        max_vram_gb=11.9,
        download_url="https://huggingface.co/ByteDance/SDXL-Lightning",
        folder_hint="ComfyUI/models/checkpoints",
        match_tokens=("sdxl", "lightning"),
        notes="Fits 6–8 GB cards at FP16 with 4-step Lightning sampling.",
    ),
    VisualModelSpec(
        id="dreamshaper-8",
        name="DreamShaper 8 (SD 1.5)",
        family="SD 1.5",
        vram_gb=4.0,
        speed="Fast",
        quality="Stylized",
        min_vram_gb=4.0,
        max_vram_gb=11.9,
        download_url="https://civitai.com/models/4384/dreamshaper",
        folder_hint="ComfyUI/models/checkpoints",
        match_tokens=("dreamshaper",),
        notes="Lightweight SD 1.5 checkpoint for 6–8 GB GPUs.",
    ),
    VisualModelSpec(
        id="sd15-lite",
        name="Lightweight SD 1.5",
        family="SD 1.5",
        vram_gb=4.0,
        speed="Fast on low VRAM",
        quality="Good",
        min_vram_gb=0.0,
        max_vram_gb=5.9,
        download_url="https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5",
        folder_hint="ComfyUI/models/checkpoints",
        match_tokens=("v1-5", "sd15", "sd-1.5", "stable-diffusion-v1"),
        notes="Use a compact SD 1.5 checkpoint when VRAM is under 6 GB.",
    ),
    VisualModelSpec(
        id="kinetic",
        name="Kinetic Motion (Offline Pillow)",
        family="Kinetic",
        vram_gb=0.0,
        speed="Instant",
        quality="Graphic",
        min_vram_gb=0.0,
        max_vram_gb=None,
        download_url="",
        folder_hint="Built in. No ComfyUI install required.",
        match_tokens=(),
        notes="Always available offline. Recommended on CPU-only machines.",
    ),
)


def piper_voices_dir() -> Path:
    """Return the writable local Piper voices directory."""
    override = (os.environ.get("LOCAL_AGENT_PIPER_VOICES") or "").strip()
    if override:
        path = Path(override).expanduser()
    elif os.name == "nt":
        path = user_data_dir() / "piper-voices"
    else:
        xdg = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
        preferred = xdg / "local-llm-agent" / "piper-voices"
        path = preferred
    path.mkdir(parents=True, exist_ok=True)
    return path


def piper_bin_dir() -> Path:
    path = user_data_dir() / "bin"
    path.mkdir(parents=True, exist_ok=True)
    return path


def piper_search_dirs() -> list[Path]:
    dirs = [
        piper_voices_dir(),
        user_data_dir() / "piper-voices",
        Path.cwd() / "models" / "piper",
        Path.home() / ".local" / "share" / "piper",
        Path.home() / "piper",
    ]
    unique: list[Path] = []
    seen: set[str] = set()
    for item in dirs:
        key = str(item)
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def find_piper_binary() -> str | None:
    for name in ("piper", "piper.exe"):
        found = shutil.which(name)
        if found:
            return found
    local = piper_bin_dir() / ("piper.exe" if os.name == "nt" else "piper")
    if local.is_file():
        return str(local)
    nested = piper_bin_dir() / "piper" / ("piper.exe" if os.name == "nt" else "piper")
    if nested.is_file():
        return str(nested)
    return None


def installed_piper_models() -> list[Path]:
    found: list[Path] = []
    seen: set[str] = set()
    env = (os.getenv("PIPER_VOICE_MODEL") or "").strip()
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env).expanduser())
    for root in piper_search_dirs():
        if root.is_file() and root.suffix == ".onnx":
            candidates.append(root)
        elif root.is_dir():
            candidates.extend(sorted(root.glob("*.onnx")))
    for path in candidates:
        if not path.is_file():
            continue
        key = path.stem.lower()
        if key in seen:
            continue
        seen.add(key)
        found.append(path)
    return found


def catalog_voice(voice_id: str) -> PiperVoiceSpec | None:
    cleaned = (voice_id or "").strip().removeprefix("piper:")
    for spec in PIPER_VOICES:
        if spec.id == cleaned:
            return spec
    return None


def recommend_reels_setup(
    hardware: HardwareInfo | None = None,
    *,
    comfy_catalog: dict[str, Any] | None = None,
) -> dict[str, Any]:
    snapshot = hardware or detect_hardware()
    gpu = primary_gpu(snapshot)
    vram = effective_vram_gb(snapshot)
    installed = {path.stem: path for path in installed_piper_models()}
    voices = [_voice_payload(spec, installed.get(spec.id), snapshot) for spec in PIPER_VOICES]
    visuals = [_visual_payload(spec, snapshot, vram, comfy_catalog or {}) for spec in VISUAL_MODELS]
    recommended_visuals = [item for item in visuals if item["recommended"]]
    return {
        "hardware": snapshot.to_dict(),
        "hardware_summary": _hardware_summary(snapshot, gpu, vram),
        "gpu_name": gpu.name if gpu else None,
        "vram_gb": round(vram, 2),
        "ram_gb": round(snapshot.ram_total_gb, 2),
        "cpu_name": snapshot.cpu_name,
        "piper_binary": find_piper_binary(),
        "piper_voices_dir": str(piper_voices_dir()),
        "voices": voices,
        "visual_models": visuals,
        "recommended_visual_ids": [item["id"] for item in recommended_visuals],
        "fit_label": _fit_label(gpu, vram),
    }


def install_piper_voice(voice_id: str, *, client: httpx.Client | None = None) -> dict[str, Any]:
    spec = catalog_voice(voice_id)
    if spec is None:
        raise ValueError(f"Unknown Piper voice: {voice_id}")
    owns_client = client is None
    http = client or httpx.Client(timeout=DOWNLOAD_TIMEOUT, follow_redirects=True)
    try:
        piper_status = ensure_piper_cli(client=http)
        dest_dir = piper_voices_dir()
        onnx_path = dest_dir / f"{spec.id}.onnx"
        json_path = dest_dir / f"{spec.id}.onnx.json"
        _download_file(http, spec.onnx_url, onnx_path)
        _download_file(http, spec.json_url, json_path)
    finally:
        if owns_client:
            http.close()
    return {
        "ok": True,
        "voice_id": spec.id,
        "onnx_path": str(onnx_path),
        "json_path": str(json_path),
        "piper": piper_status,
        "installed": onnx_path.is_file() and json_path.is_file(),
    }


def ensure_piper_cli(*, client: httpx.Client | None = None) -> dict[str, Any]:
    existing = find_piper_binary()
    if existing:
        return {"available": True, "path": existing, "installed": False}
    owns_client = client is None
    http = client or httpx.Client(timeout=DOWNLOAD_TIMEOUT, follow_redirects=True)
    try:
        archive_name, url = _piper_archive()
        archive_path = piper_bin_dir() / archive_name
        _download_file(http, url, archive_path)
        _extract_piper(archive_path, piper_bin_dir())
        archive_path.unlink(missing_ok=True)
    finally:
        if owns_client:
            http.close()
    binary = find_piper_binary()
    if not binary:
        raise RuntimeError("Piper downloaded but the piper binary was not found.")
    return {"available": True, "path": binary, "installed": True}


def _voice_payload(spec: PiperVoiceSpec, installed: Path | None, hardware: HardwareInfo) -> dict[str, Any]:
    ram = hardware.ram_total_gb
    fit = "Runs fast on CPU"
    if ram >= 32:
        fit = f"Instant on {hardware.cpu_name} / {ram:.0f} GB RAM"
    elif ram >= 8:
        fit = "Runs fast on CPU on this machine"
    return {
        "id": spec.id,
        "voice_id": f"piper:{spec.id}",
        "name": spec.name,
        "gender_style": spec.gender_style,
        "size_mb": spec.size_mb,
        "quality": spec.quality,
        "hardware_fit": fit,
        "installed": installed is not None,
        "path": str(installed) if installed else None,
        "onnx_url": spec.onnx_url,
        "engine": "piper",
    }


def _visual_payload(
    spec: VisualModelSpec,
    hardware: HardwareInfo,
    vram: float,
    catalog: dict[str, Any],
) -> dict[str, Any]:
    detected_name = _match_comfy_model(spec, catalog)
    recommended = _visual_recommended(spec, vram)
    gpu = primary_gpu(hardware)
    fit = _fit_label(gpu, vram)
    if spec.id == "kinetic":
        fit_text = "Recommended on CPU / low VRAM" if vram < 6 else "Always available offline fallback"
        installed = True
        can_use = True
    else:
        fit_text = f"Recommended for your {fit}" if recommended else f"Needs about {spec.vram_gb:.0f} GB VRAM"
        installed = bool(detected_name)
        can_use = installed
    return {
        "id": spec.id,
        "name": spec.name,
        "family": spec.family,
        "vram_gb": spec.vram_gb,
        "speed": spec.speed,
        "quality": spec.quality,
        "hardware_fit": fit_text,
        "recommended": recommended,
        "installed": installed,
        "comfy_model": detected_name,
        "can_use": can_use,
        "download_url": spec.download_url or None,
        "folder_hint": spec.folder_hint,
        "notes": spec.notes,
        "engine": "kinetic" if spec.id == "kinetic" else "comfyui",
    }


def _visual_recommended(spec: VisualModelSpec, vram: float) -> bool:
    if spec.id == "kinetic":
        return vram < 6.0
    if vram >= 12.0:
        return spec.id in {"flux-schnell", "sdxl-turbo", "realvisxl-lightning"}
    if vram >= 6.0:
        return spec.id in {"sdxl-lightning-fp16", "dreamshaper-8", "sdxl-turbo"}
    return spec.id in {"kinetic", "sd15-lite"}


def _match_comfy_model(spec: VisualModelSpec, catalog: dict[str, Any]) -> str | None:
    if spec.id == "kinetic" or not spec.match_tokens:
        return None
    names: list[str] = []
    for group in ("checkpoints", "diffusion_models"):
        for item in catalog.get(group) or []:
            if isinstance(item, dict) and item.get("name"):
                names.append(str(item["name"]))
            elif item:
                names.append(str(item))
    tokens = tuple(token.lower() for token in spec.match_tokens)
    for name in names:
        lowered = name.lower()
        if all(token in lowered for token in tokens[:1]) and any(token in lowered for token in tokens):
            if spec.id == "sdxl-turbo" and not any(token in lowered for token in ("turbo", "lightning")):
                continue
            if spec.id == "flux-schnell" and "flux" not in lowered:
                continue
            return name
    return None


def _hardware_summary(hardware: HardwareInfo, gpu: Any, vram: float) -> str:
    gpu_bit = f"{gpu.name} ({vram:.0f} GB)" if gpu and vram else "CPU only"
    return f"{gpu_bit} · {hardware.ram_total_gb:.0f} GB RAM · {hardware.cpu_name}"


def _fit_label(gpu: Any, vram: float) -> str:
    if gpu and vram:
        return f"{gpu.name} ({vram:.0f} GB)"
    return "CPU"


def _piper_archive() -> tuple[str, str]:
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Windows":
        name = "piper_windows_amd64.zip"
    elif system == "Darwin" and machine in {"arm64", "aarch64"}:
        name = "piper_macos_aarch64.tar.gz"
    elif system == "Darwin":
        name = "piper_macos_x64.tar.gz"
    elif machine in {"aarch64", "arm64"}:
        name = "piper_linux_aarch64.tar.gz"
    else:
        name = "piper_linux_x86_64.tar.gz"
    return name, f"{PIPER_RELEASE}/{name}"


def _download_file(client: httpx.Client, url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url) as response:
        response.raise_for_status()
        with tmp.open("wb") as handle:
            for chunk in response.iter_bytes():
                handle.write(chunk)
    tmp.replace(dest)


def _extract_piper(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip" or archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(dest)
        return
    with tarfile.open(archive, "r:gz") as tar:
        try:
            tar.extractall(dest, filter="data")
        except TypeError:
            tar.extractall(dest)
    binary = dest / "piper" / "piper"
    if binary.is_file():
        binary.chmod(binary.stat().st_mode | 0o111)
