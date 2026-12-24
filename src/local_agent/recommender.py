"""Rank local LLMs for agent and tool-calling work against detected hardware."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from local_agent.hardware import HardwareInfo, effective_vram_gb, primary_gpu

FIT_GPU_FAST = "gpu_fast"
FIT_HYBRID = "hybrid"
FIT_CPU_ONLY = "cpu_only"
FIT_TOO_LARGE = "too_large"

FIT_LABELS = {
    FIT_GPU_FAST: "Runs on GPU · Fast",
    FIT_HYBRID: "Hybrid GPU + RAM · Moderate",
    FIT_CPU_ONLY: "CPU Only · Slower",
    FIT_TOO_LARGE: "Too Large",
}

FIT_RANK = {
    FIT_GPU_FAST: 0,
    FIT_HYBRID: 1,
    FIT_CPU_ONLY: 2,
    FIT_TOO_LARGE: 3,
}

TOOL_RANK = {"excellent": 0, "good": 1, "basic": 2}

GPU_FAST_HEADROOM = 0.92
HYBRID_RAM_FRACTION = 0.65
CPU_RAM_FRACTION = 0.70
DISCRETE_GPU_MIN_VRAM_GB = 4.0


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """A curated local model with hardware and tool-calling metadata."""

    id: str
    name: str
    ollama_tag: str
    lm_studio_hint: str
    params_b: float
    quantization: str
    vram_gb: float
    ram_gb: float
    disk_gb: float
    tool_calling: str
    category: str
    summary: str
    family_rank: int = 50

    @property
    def pull_command(self) -> str:
        return f"ollama pull {self.ollama_tag}"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["pull_command"] = self.pull_command
        payload.pop("family_rank", None)
        return payload


# Q4_K_M / default Ollama quants. vram_gb includes comfortable KV-cache headroom.
CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="qwen2.5-3b",
        name="Qwen2.5 3B Instruct",
        ollama_tag="qwen2.5:3b",
        lm_studio_hint="Qwen2.5 3B Instruct Q4_K_M",
        params_b=3,
        quantization="Q4_K_M",
        vram_gb=3.2,
        ram_gb=6.0,
        disk_gb=2.0,
        tool_calling="excellent",
        category="Lightweight",
        summary="Small Qwen2.5 model with reliable tool calling on 4–6 GB GPUs and modest laptops.",
        family_rank=2,
    ),
    ModelSpec(
        id="llama3.2-3b",
        name="Llama 3.2 3B Instruct",
        ollama_tag="llama3.2:3b",
        lm_studio_hint="Llama 3.2 3B Instruct Q4_K_M",
        params_b=3,
        quantization="Q4_K_M",
        vram_gb=3.4,
        ram_gb=6.0,
        disk_gb=2.0,
        tool_calling="good",
        category="Lightweight",
        summary="Compact Llama 3.2 model for low-VRAM machines that still need basic tool use.",
        family_rank=8,
    ),
    ModelSpec(
        id="qwen2.5-7b",
        name="Qwen2.5 7B Instruct",
        ollama_tag="qwen2.5:7b",
        lm_studio_hint="Qwen2.5 7B Instruct Q4_K_M",
        params_b=7,
        quantization="Q4_K_M",
        vram_gb=6.4,
        ram_gb=10.0,
        disk_gb=4.7,
        tool_calling="excellent",
        category="Agent / Tool Calling",
        summary="Default agent model: strong native tool calling and a small 8 GB GPU footprint.",
        family_rank=2,
    ),
    ModelSpec(
        id="qwen3-8b",
        name="Qwen3 8B",
        ollama_tag="qwen3:8b",
        lm_studio_hint="Qwen3 8B Q4_K_M",
        params_b=8,
        quantization="Q4_K_M",
        vram_gb=6.8,
        ram_gb=10.0,
        disk_gb=5.2,
        tool_calling="excellent",
        category="Agent / Tool Calling",
        summary="Newer Qwen3 8B with excellent tool calling; a strong pick for 8 GB GPUs.",
        family_rank=1,
    ),
    ModelSpec(
        id="llama3.1-8b",
        name="Llama 3.1 8B Instruct",
        ollama_tag="llama3.1:8b",
        lm_studio_hint="Llama 3.1 8B Instruct Q4_K_M",
        params_b=8,
        quantization="Q4_K_M",
        vram_gb=6.8,
        ram_gb=10.0,
        disk_gb=4.9,
        tool_calling="good",
        category="Agent / Tool Calling",
        summary="Widely supported 8B instruct model with solid tool use on mid-range GPUs.",
        family_rank=6,
    ),
    ModelSpec(
        id="qwen2.5-coder-7b",
        name="Qwen2.5 Coder 7B",
        ollama_tag="qwen2.5-coder:7b",
        lm_studio_hint="Qwen2.5 Coder 7B Instruct Q4_K_M",
        params_b=7,
        quantization="Q4_K_M",
        vram_gb=6.4,
        ram_gb=10.0,
        disk_gb=4.7,
        tool_calling="good",
        category="Coding",
        summary="Coding-specialized 7B model that still handles structured tool calls.",
        family_rank=4,
    ),
    ModelSpec(
        id="qwen2.5-14b",
        name="Qwen2.5 14B Instruct",
        ollama_tag="qwen2.5:14b",
        lm_studio_hint="Qwen2.5 14B Instruct Q4_K_M",
        params_b=14,
        quantization="Q4_K_M",
        vram_gb=10.5,
        ram_gb=18.0,
        disk_gb=9.0,
        tool_calling="excellent",
        category="Agent / Tool Calling",
        summary="Sweet-spot 14B agent model for 12 GB GPUs such as an RTX 4070.",
        family_rank=2,
    ),
    ModelSpec(
        id="qwen3-14b",
        name="Qwen3 14B",
        ollama_tag="qwen3:14b",
        lm_studio_hint="Qwen3 14B Q4_K_M",
        params_b=14,
        quantization="Q4_K_M",
        vram_gb=10.8,
        ram_gb=18.0,
        disk_gb=9.3,
        tool_calling="excellent",
        category="Agent / Tool Calling",
        summary="Qwen3 14B: strongest 12–16 GB tool-calling model in this catalog.",
        family_rank=1,
    ),
    ModelSpec(
        id="qwen2.5-coder-14b",
        name="Qwen2.5 Coder 14B",
        ollama_tag="qwen2.5-coder:14b",
        lm_studio_hint="Qwen2.5 Coder 14B Instruct Q4_K_M",
        params_b=14,
        quantization="Q4_K_M",
        vram_gb=10.5,
        ram_gb=18.0,
        disk_gb=9.0,
        tool_calling="good",
        category="Coding",
        summary="14B coding model for refactors and repo work when 12 GB of VRAM is available.",
        family_rank=4,
    ),
    ModelSpec(
        id="gemma3-12b",
        name="Gemma 3 12B Instruct",
        ollama_tag="gemma3:12b",
        lm_studio_hint="Gemma 3 12B Instruct Q4_K_M",
        params_b=12,
        quantization="Q4_K_M",
        vram_gb=10.0,
        ram_gb=16.0,
        disk_gb=8.1,
        tool_calling="good",
        category="Agent / Tool Calling",
        summary="Google Gemma 3 12B instruct model; capable general assistant on 12 GB GPUs.",
        family_rank=5,
    ),
    ModelSpec(
        id="deepseek-r1-14b",
        name="DeepSeek R1 Distill 14B",
        ollama_tag="deepseek-r1:14b",
        lm_studio_hint="DeepSeek R1 Distill Qwen 14B Q4_K_M",
        params_b=14,
        quantization="Q4_K_M",
        vram_gb=10.8,
        ram_gb=18.0,
        disk_gb=9.0,
        tool_calling="basic",
        category="Reasoning",
        summary="Reasoning-focused 14B distill; useful for analysis, weaker native tool calling.",
        family_rank=7,
    ),
    ModelSpec(
        id="qwen2.5-32b",
        name="Qwen2.5 32B Instruct",
        ollama_tag="qwen2.5:32b",
        lm_studio_hint="Qwen2.5 32B Instruct Q4_K_M",
        params_b=32,
        quantization="Q4_K_M",
        vram_gb=20.5,
        ram_gb=36.0,
        disk_gb=20.0,
        tool_calling="excellent",
        category="Agent / Tool Calling",
        summary="High-end 32B agent model for 24 GB GPUs or hybrid offload with lots of RAM.",
        family_rank=2,
    ),
    ModelSpec(
        id="qwen3-32b",
        name="Qwen3 32B",
        ollama_tag="qwen3:32b",
        lm_studio_hint="Qwen3 32B Q4_K_M",
        params_b=32,
        quantization="Q4_K_M",
        vram_gb=21.0,
        ram_gb=36.0,
        disk_gb=20.0,
        tool_calling="excellent",
        category="Agent / Tool Calling",
        summary="Qwen3 32B for 24 GB cards and 32 GB+ Apple Silicon unified memory.",
        family_rank=1,
    ),
    ModelSpec(
        id="qwen2.5-coder-32b",
        name="Qwen2.5 Coder 32B",
        ollama_tag="qwen2.5-coder:32b",
        lm_studio_hint="Qwen2.5 Coder 32B Instruct Q4_K_M",
        params_b=32,
        quantization="Q4_K_M",
        vram_gb=20.5,
        ram_gb=36.0,
        disk_gb=20.0,
        tool_calling="good",
        category="Coding",
        summary="32B coding model for large refactors on high-VRAM or unified-memory machines.",
        family_rank=4,
    ),
    ModelSpec(
        id="llama3.3-70b",
        name="Llama 3.3 70B Instruct",
        ollama_tag="llama3.3:70b",
        lm_studio_hint="Llama 3.3 70B Instruct Q4_K_M",
        params_b=70,
        quantization="Q4_K_M",
        vram_gb=42.0,
        ram_gb=72.0,
        disk_gb=43.0,
        tool_calling="excellent",
        category="Agent / Tool Calling",
        summary="Frontier-size local Llama; needs 48 GB+ VRAM or a large hybrid RAM pool.",
        family_rank=3,
    ),
)


def recommend_models(
    hardware: HardwareInfo,
    installed_models: list[str] | None = None,
) -> dict[str, Any]:
    """Classify catalog models for this machine and return a ranked recommendation payload."""
    installed = [str(name) for name in (installed_models or []) if str(name).strip()]
    vram = effective_vram_gb(hardware)
    gpu = primary_gpu(hardware)
    rows: list[dict[str, Any]] = []
    for spec in CATALOG:
        fit = classify_fit(spec, hardware, effective_vram=vram)
        row = spec.to_dict()
        row.update(
            {
                "fit": fit,
                "fit_label": FIT_LABELS[fit],
                "recommended": False,
                "reason": None,
                "installed": _is_installed(spec, installed),
            }
        )
        rows.append(row)

    rows.sort(key=_rank_key)
    top_pick = next((row for row in rows if row["fit"] != FIT_TOO_LARGE), None)
    if top_pick is not None:
        top_pick["recommended"] = True
        top_pick["reason"] = _recommendation_reason(top_pick, hardware, vram, gpu)

    return {
        "tier_label": _tier_label(hardware, vram, top_pick),
        "hardware_summary": hardware_summary(hardware),
        "top_pick": top_pick,
        "recommendations": rows,
    }


def classify_fit(
    spec: ModelSpec,
    hardware: HardwareInfo,
    *,
    effective_vram: float | None = None,
) -> str:
    """Return gpu_fast, hybrid, cpu_only, or too_large for one model."""
    vram = effective_vram_gb(hardware) if effective_vram is None else float(effective_vram)
    gpu = primary_gpu(hardware)
    unified = bool(gpu and gpu.unified_memory)
    discrete = bool(
        gpu
        and not gpu.unified_memory
        and (gpu.vram_total_gb or 0) >= DISCRETE_GPU_MIN_VRAM_GB
    )

    if vram > 0 and _fits_gpu(spec, vram, unified=unified):
        return FIT_GPU_FAST
    if discrete and spec.vram_gb <= vram + hardware.ram_total_gb * HYBRID_RAM_FRACTION:
        return FIT_HYBRID
    if spec.ram_gb <= hardware.ram_total_gb * CPU_RAM_FRACTION:
        return FIT_CPU_ONLY
    return FIT_TOO_LARGE


def hardware_summary(hardware: HardwareInfo) -> str:
    """Short human-readable summary of the detected machine."""
    gpu = primary_gpu(hardware)
    parts = [
        f"{hardware.os_name} {hardware.arch}".strip(),
        hardware.cpu_name,
        f"{hardware.ram_total_gb:.1f} GB RAM",
    ]
    if gpu:
        if gpu.unified_memory and gpu.vram_total_gb:
            parts.append(f"{gpu.name} unified memory (~{gpu.vram_total_gb:.1f} GB usable)")
        elif gpu.vram_total_gb:
            parts.append(f"{gpu.name} ({gpu.vram_total_gb:.1f} GB VRAM)")
        else:
            parts.append(gpu.name)
    else:
        parts.append("no discrete GPU")
    parts.append(f"{hardware.disk_free_gb:.1f} GB free disk")
    parts.append(hardware.compute_backend.upper())
    return " · ".join(part for part in parts if part)


def _fits_gpu(spec: ModelSpec, vram: float, *, unified: bool) -> bool:
    if unified:
        return spec.vram_gb <= vram
    return spec.vram_gb <= vram * GPU_FAST_HEADROOM


def _rank_key(row: dict[str, Any]) -> tuple[Any, ...]:
    spec = next(item for item in CATALOG if item.id == row["id"])
    return (
        FIT_RANK.get(str(row["fit"]), 9),
        TOOL_RANK.get(str(row["tool_calling"]), 9),
        -float(row["params_b"]),
        spec.family_rank,
        str(row["name"]),
    )


def _is_installed(spec: ModelSpec, installed_models: list[str]) -> bool:
    tag = spec.ollama_tag.lower()
    compact_tag = _compact(tag)
    family = _compact(spec.ollama_tag.split(":")[0])
    size = _compact(spec.ollama_tag.split(":")[-1])
    for raw in installed_models:
        name = raw.lower().strip()
        if not name:
            continue
        if name == tag or name.startswith(f"{tag}-") or name.startswith(f"{tag}:"):
            return True
        compact_name = _compact(name)
        if compact_tag and compact_tag in compact_name:
            return True
        coder_ok = "coder" in family or "coder" not in compact_name
        if family and size and family in compact_name and size in compact_name and coder_ok:
            return True
    return False


def _compact(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _recommendation_reason(
    row: dict[str, Any],
    hardware: HardwareInfo,
    vram: float,
    gpu: Any,
) -> str:
    tool = row.get("tool_calling")
    tool_phrase = (
        "strong native tool calling"
        if tool == "excellent"
        else "usable tool calling"
        if tool == "good"
        else "basic tool calling"
    )
    fit = row.get("fit")
    if fit == FIT_GPU_FAST and gpu is not None and gpu.unified_memory:
        return (
            f"Fits in your {vram:.1f} GB Apple Silicon unified memory with {tool_phrase}."
        )
    if fit == FIT_GPU_FAST and gpu is not None and gpu.vram_total_gb:
        short_name = _short_gpu_name(gpu.name)
        return (
            f"Fits comfortably in your {gpu.vram_total_gb:.1f} GB {short_name} VRAM "
            f"with {tool_phrase}."
        )
    if fit == FIT_HYBRID and gpu is not None:
        short_name = _short_gpu_name(gpu.name)
        return (
            f"Too large for full GPU offload on {short_name}, but hybrid GPU + RAM "
            f"fits with {hardware.ram_total_gb:.0f} GB system memory and {tool_phrase}."
        )
    if fit == FIT_CPU_ONLY:
        return (
            f"Runs on CPU with your {hardware.ram_total_gb:.0f} GB RAM; expect slower "
            f"token generation and {tool_phrase}."
        )
    return f"{row.get('name')} is the best runnable match for this machine."


def _short_gpu_name(name: str) -> str:
    cleaned = re.sub(r"^NVIDIA\s+", "", name, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"^GeForce\s+", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned or name


def _tier_label(
    hardware: HardwareInfo,
    vram: float,
    top_pick: dict[str, Any] | None,
) -> str:
    if top_pick is None:
        return "No local model fits this machine"
    fit_label = str(top_pick.get("fit_label") or "")
    if hardware.compute_backend == "cuda" and vram:
        return f"{fit_label} · {vram:.1f} GB CUDA VRAM"
    if hardware.compute_backend == "metal" and vram:
        return f"{fit_label} · {vram:.1f} GB unified memory"
    if hardware.compute_backend == "gpu" and vram:
        return f"{fit_label} · {vram:.1f} GB GPU memory"
    return f"{fit_label} · {hardware.ram_total_gb:.0f} GB RAM"
