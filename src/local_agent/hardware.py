"""Cross-platform hardware detection for local LLM recommendations."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PROBE_TIMEOUT_SECONDS = 3.0
WINDOWS_POWERSHELL_TIMEOUT_SECONDS = 5.0
APPLE_UNIFIED_MEMORY_FRACTION = 0.75
_MIB = 1024.0
_GIB = 1024.0 ** 3


@dataclass(slots=True)
class GPUInfo:
    """One detected GPU or unified-memory accelerator."""

    name: str
    vendor: str
    vram_total_gb: float | None
    vram_free_gb: float | None
    unified_memory: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["vram_total_gb"] = _round_gb(self.vram_total_gb)
        payload["vram_free_gb"] = _round_gb(self.vram_free_gb)
        return payload


@dataclass(slots=True)
class HardwareInfo:
    """Snapshot of the machine that will run local models."""

    os_name: str
    os_version: str
    arch: str
    cpu_name: str
    cpu_cores_logical: int
    ram_total_gb: float
    ram_available_gb: float
    gpus: list[GPUInfo] = field(default_factory=list)
    disk_free_gb: float = 0.0
    compute_backend: str = "cpu"

    def to_dict(self) -> dict[str, Any]:
        return {
            "os_name": self.os_name,
            "os_version": self.os_version,
            "arch": self.arch,
            "cpu_name": self.cpu_name,
            "cpu_cores_logical": self.cpu_cores_logical,
            "ram_total_gb": _round_gb(self.ram_total_gb) or 0.0,
            "ram_available_gb": _round_gb(self.ram_available_gb) or 0.0,
            "gpus": [gpu.to_dict() for gpu in self.gpus],
            "disk_free_gb": _round_gb(self.disk_free_gb) or 0.0,
            "compute_backend": self.compute_backend,
        }


def detect_hardware(path: str | Path | None = None) -> HardwareInfo:
    """Detect CPU, RAM, GPU/VRAM, and free disk space without extra packages."""
    os_name = platform.system() or "Unknown"
    os_version = platform.version() or platform.release() or ""
    arch = platform.machine() or ""
    cpu_name = _detect_cpu_name()
    cpu_cores = os.cpu_count() or 1
    ram_total, ram_available = _detect_memory()
    gpus = _detect_gpus(os_name=os_name, arch=arch, ram_total_gb=ram_total)
    disk_free = _detect_disk_free_gb(path)
    return HardwareInfo(
        os_name=os_name,
        os_version=os_version,
        arch=arch,
        cpu_name=cpu_name,
        cpu_cores_logical=int(cpu_cores),
        ram_total_gb=ram_total,
        ram_available_gb=ram_available,
        gpus=gpus,
        disk_free_gb=disk_free,
        compute_backend=_compute_backend(os_name=os_name, arch=arch, gpus=gpus),
    )


def parse_nvidia_smi_csv(text: str) -> list[GPUInfo]:
    """Parse `nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits`."""
    gpus: list[GPUInfo] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line or line.lower().startswith("name"):
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2 or not parts[0]:
            continue
        total = _mib_to_gb(parts[1]) if len(parts) > 1 else None
        free = _mib_to_gb(parts[2]) if len(parts) > 2 else None
        gpus.append(
            GPUInfo(
                name=parts[0],
                vendor="NVIDIA",
                vram_total_gb=total,
                vram_free_gb=free,
                unified_memory=False,
            )
        )
    return gpus


def primary_gpu(hardware: HardwareInfo) -> GPUInfo | None:
    """Return the GPU with the most usable memory, if any."""
    ranked = [
        gpu
        for gpu in hardware.gpus
        if gpu.vram_total_gb is not None and gpu.vram_total_gb > 0
    ]
    if ranked:
        return max(ranked, key=lambda gpu: gpu.vram_total_gb or 0.0)
    return hardware.gpus[0] if hardware.gpus else None


def effective_vram_gb(hardware: HardwareInfo) -> float:
    """VRAM budget used for fit checks, including Apple unified memory."""
    gpu = primary_gpu(hardware)
    if gpu is None:
        return 0.0
    if gpu.unified_memory:
        if gpu.vram_total_gb:
            return float(gpu.vram_total_gb)
        return round(hardware.ram_total_gb * APPLE_UNIFIED_MEMORY_FRACTION, 2)
    return float(gpu.vram_total_gb or 0.0)


def _detect_cpu_name() -> str:
    system = platform.system()
    try:
        if system == "Windows":
            name = _windows_cpu_name()
            if name:
                return name
        elif system == "Linux":
            name = _linux_cpu_name()
            if name:
                return name
        elif system == "Darwin":
            name = _run_text(["sysctl", "-n", "machdep.cpu.brand_string"])
            if name:
                return name.strip()
    except Exception:  # noqa: BLE001 - CPU name is best-effort
        pass
    fallback = (platform.processor() or "").strip()
    return fallback or platform.machine() or "Unknown CPU"


def _windows_cpu_name() -> str | None:
    try:
        import winreg
    except ImportError:
        return None
    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as key:
            value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
    except OSError:
        return None
    name = str(value).strip()
    return name or None


def _linux_cpu_name() -> str | None:
    text = _read_text(Path("/proc/cpuinfo"))
    if not text:
        return None
    for key in ("model name", "Hardware", "cpu model", "Processor"):
        match = re.search(rf"^{re.escape(key)}\s*:\s*(.+)$", text, flags=re.MULTILINE)
        if match:
            name = match.group(1).strip()
            if name:
                return name
    return None


def _detect_memory() -> tuple[float, float]:
    system = platform.system()
    try:
        if system == "Windows":
            return _windows_memory()
        if system == "Linux":
            return _linux_memory()
        if system == "Darwin":
            return _macos_memory()
    except Exception:  # noqa: BLE001 - never crash the UI on a memory probe
        pass
    return 0.0, 0.0


def _windows_memory() -> tuple[float, float]:
    import ctypes
    from ctypes import wintypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return status.ullTotalPhys / _GIB, status.ullAvailPhys / _GIB


def _linux_memory() -> tuple[float, float]:
    text = _read_text(Path("/proc/meminfo"))
    if not text:
        return 0.0, 0.0
    values: dict[str, float] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, raw = line.split(":", 1)
        number = re.search(r"(\d+)", raw)
        if number:
            values[key.strip()] = float(number.group(1)) / (1024.0 * 1024.0)
    total = values.get("MemTotal", 0.0)
    available = values.get("MemAvailable")
    if available is None:
        available = values.get("MemFree", 0.0) + values.get("Buffers", 0.0) + values.get("Cached", 0.0)
    return total, min(available, total) if total else available


def _macos_memory() -> tuple[float, float]:
    raw_total = _run_text(["sysctl", "-n", "hw.memsize"])
    total = float(raw_total.strip()) / _GIB if raw_total and raw_total.strip().isdigit() else 0.0
    available = _macos_available_gb(total)
    return total, available


def _macos_available_gb(total_gb: float) -> float:
    text = _run_text(["vm_stat"])
    if not text:
        return total_gb
    page_size = 4096.0
    header = re.search(r"page size of (\d+) bytes", text)
    if header:
        page_size = float(header.group(1))
    pages = {
        "free": _vm_stat_pages(text, "Pages free"),
        "inactive": _vm_stat_pages(text, "Pages inactive"),
        "speculative": _vm_stat_pages(text, "Pages speculative"),
        "purgeable": _vm_stat_pages(text, "Pages purgeable"),
    }
    available_pages = pages["free"] + pages["inactive"] + pages["speculative"] + pages["purgeable"]
    if available_pages <= 0:
        return total_gb
    available = (available_pages * page_size) / _GIB
    return min(available, total_gb) if total_gb else available


def _vm_stat_pages(text: str, label: str) -> float:
    match = re.search(rf"{re.escape(label)}:\s+(\d+)", text)
    return float(match.group(1)) if match else 0.0


def _detect_gpus(*, os_name: str, arch: str, ram_total_gb: float) -> list[GPUInfo]:
    gpus = _detect_nvidia_gpus()
    if os_name == "Darwin" and arch.lower() in {"arm64", "aarch64"}:
        apple = _apple_silicon_gpu(ram_total_gb)
        return [apple, *[gpu for gpu in gpus if gpu.vendor != "Apple"]]
    if gpus:
        return gpus
    if os_name == "Windows":
        return _windows_video_controllers()
    if os_name == "Linux":
        return _linux_fallback_gpus()
    if os_name == "Darwin":
        return _macos_fallback_gpus()
    return []


def _detect_nvidia_gpus() -> list[GPUInfo]:
    output = _run_text(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        timeout=PROBE_TIMEOUT_SECONDS,
    )
    if not output:
        return []
    try:
        return parse_nvidia_smi_csv(output)
    except Exception:  # noqa: BLE001 - malformed nvidia-smi output should not crash
        return []


def _apple_silicon_gpu(ram_total_gb: float) -> GPUInfo:
    usable = round(max(ram_total_gb, 0.0) * APPLE_UNIFIED_MEMORY_FRACTION, 2)
    chip = _run_text(["sysctl", "-n", "machdep.cpu.brand_string"]) or "Apple Silicon"
    return GPUInfo(
        name=chip.strip() or "Apple Silicon",
        vendor="Apple",
        vram_total_gb=usable,
        vram_free_gb=usable,
        unified_memory=True,
    )


def _windows_video_controllers() -> list[GPUInfo]:
    command = (
        "Get-CimInstance Win32_VideoController | "
        "Select-Object Name, AdapterRAM, AdapterCompatibility | ConvertTo-Json -Compress"
    )
    output = _run_text(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
        timeout=WINDOWS_POWERSHELL_TIMEOUT_SECONDS,
    )
    if not output:
        return []
    try:
        payload = json.loads(output)
    except json.JSONDecodeError:
        return []
    rows = payload if isinstance(payload, list) else [payload]
    gpus: list[GPUInfo] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = str(row.get("Name") or "").strip()
        if not name or _is_virtual_display(name):
            continue
        vendor = _vendor_from_name(name, str(row.get("AdapterCompatibility") or ""))
        vram = _windows_adapter_ram_gb(row.get("AdapterRAM"))
        gpus.append(
            GPUInfo(
                name=name,
                vendor=vendor,
                vram_total_gb=vram,
                vram_free_gb=None,
                unified_memory=False,
            )
        )
    return gpus


def _windows_adapter_ram_gb(raw: Any) -> float | None:
    """Convert Win32 AdapterRAM, treating the 32-bit 4 GB overflow as unknown."""
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    if value <= 0:
        # Signed 32-bit overflow often surfaces as a negative AdapterRAM.
        unsigned = value + 2**32 if value < 0 else value
        value = unsigned
    if value <= 0:
        return None
    # AdapterRAM is a 32-bit field, so cards with >4 GB commonly wrap or clamp.
    if value >= 4 * 1024**3 - 1024**2:
        return None
    return value / _GIB


def _linux_fallback_gpus() -> list[GPUInfo]:
    gpus = _linux_drm_gpus()
    if gpus:
        return gpus
    return _linux_lspci_gpus()


def _linux_drm_gpus() -> list[GPUInfo]:
    drm = Path("/sys/class/drm")
    if not drm.is_dir():
        return []
    gpus: list[GPUInfo] = []
    seen: set[str] = set()
    for card in sorted(drm.glob("card[0-9]*")):
        if "-" in card.name:
            continue
        device = card / "device"
        vendor_id = (_read_text(device / "vendor") or "").strip().lower()
        pci_name = _linux_pci_device_name(device)
        vendor = _vendor_from_pci(vendor_id, pci_name)
        name = pci_name or f"{vendor} GPU"
        vram = _linux_drm_vram_gb(device)
        key = f"{name}:{vram}"
        if key in seen:
            continue
        seen.add(key)
        gpus.append(
            GPUInfo(
                name=name,
                vendor=vendor,
                vram_total_gb=vram,
                vram_free_gb=None,
                unified_memory=False,
            )
        )
    return gpus


def _linux_drm_vram_gb(device: Path) -> float | None:
    for filename in ("mem_info_vram_total", "mem_info_vis_vram_total"):
        raw = _read_text(device / filename)
        if raw and raw.strip().isdigit():
            return int(raw.strip()) / _GIB
    return None


def _linux_pci_device_name(device: Path) -> str | None:
    uevent = _read_text(device / "uevent") or ""
    slot = None
    for line in uevent.splitlines():
        if line.startswith("PCI_SLOT_NAME="):
            slot = line.split("=", 1)[1].strip()
            break
    if not slot:
        return None
    output = _run_text(["lspci", "-s", slot])
    if not output:
        return None
    # "01:00.0 VGA compatible controller: NVIDIA Corporation GA104 [GeForce RTX 3070]"
    if ": " in output:
        return output.split(": ", 1)[1].strip()
    return output.strip() or None


def _linux_lspci_gpus() -> list[GPUInfo]:
    output = _run_text(["lspci"])
    if not output:
        return []
    gpus: list[GPUInfo] = []
    for line in output.splitlines():
        lowered = line.lower()
        if not any(token in lowered for token in ("vga compatible controller", "3d controller", "display controller")):
            continue
        name = line.split(": ", 1)[1].strip() if ": " in line else line.strip()
        if not name:
            continue
        gpus.append(
            GPUInfo(
                name=name,
                vendor=_vendor_from_name(name, ""),
                vram_total_gb=None,
                vram_free_gb=None,
                unified_memory=False,
            )
        )
    return gpus


def _macos_fallback_gpus() -> list[GPUInfo]:
    output = _run_text(["system_profiler", "SPDisplaysDataType", "-json"], timeout=5.0)
    if not output:
        return []
    try:
        payload = json.loads(output)
    except json.JSONDecodeError:
        return []
    rows = payload.get("SPDisplaysDataType") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return []
    gpus: list[GPUInfo] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = str(row.get("sppci_model") or row.get("_name") or "").strip()
        if not name:
            continue
        vram = _parse_macos_vram(row.get("spdisplays_vram") or row.get("spdisplays_vram_shared"))
        gpus.append(
            GPUInfo(
                name=name,
                vendor=_vendor_from_name(name, str(row.get("spdisplays_vendor") or "")),
                vram_total_gb=vram,
                vram_free_gb=None,
                unified_memory=False,
            )
        )
    return gpus


def _parse_macos_vram(raw: Any) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip().lower()
    match = re.search(r"([\d.]+)\s*(gb|mb)", text)
    if not match:
        return None
    amount = float(match.group(1))
    return amount if match.group(2) == "gb" else amount / 1024.0


def _detect_disk_free_gb(path: str | Path | None) -> float:
    candidates: list[Path] = []
    if path is not None:
        candidates.append(Path(path))
    candidates.extend([Path.cwd(), Path.home()])
    for candidate in candidates:
        try:
            target = candidate if candidate.exists() else candidate.parent
            usage = shutil.disk_usage(target)
            return usage.free / _GIB
        except OSError:
            continue
    return 0.0


def _compute_backend(*, os_name: str, arch: str, gpus: list[GPUInfo]) -> str:
    if any(gpu.vendor == "NVIDIA" for gpu in gpus):
        return "cuda"
    if os_name == "Darwin" and arch.lower() in {"arm64", "aarch64"}:
        return "metal"
    if any((gpu.vram_total_gb or 0) > 0 and not gpu.unified_memory for gpu in gpus):
        return "gpu"
    if any(gpu.unified_memory for gpu in gpus):
        return "metal"
    return "cpu"


def _vendor_from_name(name: str, compatibility: str) -> str:
    blob = f"{name} {compatibility}".lower()
    if "nvidia" in blob:
        return "NVIDIA"
    if "amd" in blob or "radeon" in blob or "ati " in blob:
        return "AMD"
    if "intel" in blob:
        return "Intel"
    if "apple" in blob:
        return "Apple"
    return compatibility.strip() or "Unknown"


def _vendor_from_pci(vendor_id: str, name: str | None) -> str:
    mapping = {
        "0x10de": "NVIDIA",
        "0x1002": "AMD",
        "0x8086": "Intel",
        "0x106b": "Apple",
    }
    if vendor_id in mapping:
        return mapping[vendor_id]
    return _vendor_from_name(name or "", "")


def _is_virtual_display(name: str) -> bool:
    lowered = name.lower()
    return any(
        token in lowered
        for token in ("microsoft basic", "remote desktop", "virtual", "hyper-v", "citrix")
    )


def _run_text(command: list[str], timeout: float = PROBE_TIMEOUT_SECONDS) -> str | None:
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "timeout": timeout,
        "check": False,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        completed = subprocess.run(command, **kwargs)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError, ValueError):
        return None
    if completed.returncode != 0:
        return None
    text = (completed.stdout or "").strip()
    return text or None


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _mib_to_gb(raw: str) -> float | None:
    cleaned = re.sub(r"[^0-9.]+", "", raw or "")
    if not cleaned:
        return None
    try:
        return float(cleaned) / _MIB
    except ValueError:
        return None


def _round_gb(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 2)
