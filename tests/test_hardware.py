"""Hardware detection, model recommendations, CLI, and /api/hardware."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from local_agent.cli import app
from local_agent.config import load_settings
from local_agent.hardware import (
    GPUInfo,
    HardwareInfo,
    detect_hardware,
    parse_nvidia_smi_csv,
)
from local_agent.recommender import CATALOG, classify_fit, recommend_models
from local_agent.web.app import create_app

NVIDIA_SMI_SAMPLE = """\
NVIDIA GeForce RTX 4070, 12282, 11011
NVIDIA GeForce RTX 3060, 12288, 8000
"""


def _hardware(
    *,
    ram_total_gb: float,
    gpus: list[GPUInfo] | None = None,
    compute_backend: str = "cpu",
    os_name: str = "Windows",
    arch: str = "AMD64",
    cpu_name: str = "Test CPU",
    disk_free_gb: float = 200.0,
) -> HardwareInfo:
    return HardwareInfo(
        os_name=os_name,
        os_version="test",
        arch=arch,
        cpu_name=cpu_name,
        cpu_cores_logical=16,
        ram_total_gb=ram_total_gb,
        ram_available_gb=ram_total_gb * 0.6,
        gpus=gpus or [],
        disk_free_gb=disk_free_gb,
        compute_backend=compute_backend,
    )


def _fit_map(payload: dict) -> dict[str, str]:
    return {row["ollama_tag"]: row["fit"] for row in payload["recommendations"]}


def test_parse_nvidia_smi_csv_reads_name_and_memory() -> None:
    gpus = parse_nvidia_smi_csv(NVIDIA_SMI_SAMPLE)
    assert len(gpus) == 2
    assert gpus[0].name == "NVIDIA GeForce RTX 4070"
    assert gpus[0].vendor == "NVIDIA"
    assert gpus[0].vram_total_gb == pytest.approx(12282 / 1024, rel=1e-3)
    assert gpus[0].vram_free_gb == pytest.approx(11011 / 1024, rel=1e-3)
    assert gpus[0].unified_memory is False


def test_nvidia_smi_unavailable_falls_back_without_crashing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("local_agent.hardware._detect_nvidia_gpus", lambda: [])
    monkeypatch.setattr("local_agent.hardware.platform.system", lambda: "Linux")
    monkeypatch.setattr("local_agent.hardware._linux_fallback_gpus", lambda: [])
    snapshot = detect_hardware()
    assert snapshot.os_name
    assert snapshot.cpu_cores_logical >= 1
    assert snapshot.ram_total_gb >= 0
    assert snapshot.compute_backend in {"cuda", "metal", "gpu", "cpu"}
    assert isinstance(snapshot.to_dict()["gpus"], list)


def test_detect_hardware_never_raises() -> None:
    snapshot = detect_hardware()
    payload = snapshot.to_dict()
    assert payload["cpu_name"]
    assert "compute_backend" in payload
    assert payload["disk_free_gb"] >= 0


def test_recommend_rtx_4070_12gb_prefers_14b_tool_caller() -> None:
    hardware = _hardware(
        ram_total_gb=64,
        compute_backend="cuda",
        cpu_name="AMD Ryzen 7",
        gpus=[
            GPUInfo(
                name="NVIDIA GeForce RTX 4070",
                vendor="NVIDIA",
                vram_total_gb=12.0,
                vram_free_gb=11.2,
            )
        ],
    )
    payload = recommend_models(hardware, installed_models=["qwen2.5:14b"])
    fits = _fit_map(payload)
    assert fits["qwen2.5:14b"] == "gpu_fast"
    assert fits["qwen3:14b"] == "gpu_fast"
    assert fits["qwen2.5:32b"] == "hybrid"
    assert fits["qwen3:32b"] == "hybrid"
    top = payload["top_pick"]
    assert top is not None
    assert top["recommended"] is True
    assert top["ollama_tag"] in {"qwen2.5:14b", "qwen3:14b"}
    assert top["fit"] == "gpu_fast"
    assert top["tool_calling"] == "excellent"
    assert "12.0 GB" in (top["reason"] or "")
    installed = next(row for row in payload["recommendations"] if row["ollama_tag"] == "qwen2.5:14b")
    assert installed["installed"] is True
    assert payload["tier_label"]
    assert "RTX 4070" in payload["hardware_summary"]


def test_recommend_8gb_gpu_keeps_7b_on_gpu() -> None:
    hardware = _hardware(
        ram_total_gb=32,
        compute_backend="cuda",
        gpus=[
            GPUInfo(
                name="NVIDIA GeForce RTX 3070",
                vendor="NVIDIA",
                vram_total_gb=8.0,
                vram_free_gb=7.4,
            )
        ],
    )
    payload = recommend_models(hardware)
    fits = _fit_map(payload)
    assert fits["qwen3:8b"] == "gpu_fast"
    assert fits["qwen2.5:7b"] == "gpu_fast"
    assert fits["qwen2.5:14b"] == "hybrid"
    assert payload["top_pick"]["fit"] == "gpu_fast"
    assert payload["top_pick"]["params_b"] <= 8


def test_recommend_24gb_gpu_fits_32b() -> None:
    hardware = _hardware(
        ram_total_gb=64,
        compute_backend="cuda",
        gpus=[
            GPUInfo(
                name="NVIDIA GeForce RTX 4090",
                vendor="NVIDIA",
                vram_total_gb=24.0,
                vram_free_gb=22.0,
            )
        ],
    )
    payload = recommend_models(hardware)
    fits = _fit_map(payload)
    assert fits["qwen3:32b"] == "gpu_fast"
    assert fits["qwen2.5:32b"] == "gpu_fast"
    assert payload["top_pick"]["ollama_tag"] in {"qwen3:32b", "qwen2.5:32b"}
    assert payload["top_pick"]["fit"] == "gpu_fast"


def test_recommend_apple_silicon_32gb_unified_memory() -> None:
    hardware = _hardware(
        ram_total_gb=32,
        compute_backend="metal",
        os_name="Darwin",
        arch="arm64",
        cpu_name="Apple M2 Pro",
        gpus=[
            GPUInfo(
                name="Apple M2 Pro",
                vendor="Apple",
                vram_total_gb=24.0,
                vram_free_gb=24.0,
                unified_memory=True,
            )
        ],
    )
    payload = recommend_models(hardware)
    fits = _fit_map(payload)
    assert fits["qwen3:32b"] == "gpu_fast"
    assert fits["llama3.3:70b"] == "too_large"
    assert payload["top_pick"]["fit"] == "gpu_fast"
    assert payload["top_pick"]["params_b"] >= 14
    assert "unified memory" in (payload["top_pick"]["reason"] or "").lower()


def test_recommend_cpu_only_16gb_laptop() -> None:
    hardware = _hardware(ram_total_gb=16, compute_backend="cpu", gpus=[])
    payload = recommend_models(hardware)
    fits = _fit_map(payload)
    assert fits["qwen2.5:3b"] == "cpu_only"
    assert fits["qwen3:8b"] == "cpu_only"
    assert fits["qwen2.5:14b"] == "too_large"
    assert payload["top_pick"]["fit"] == "cpu_only"
    assert payload["top_pick"]["tool_calling"] == "excellent"
    spec = next(item for item in payload["recommendations"] if item["ollama_tag"] == "qwen3:8b")
    model = next(item for item in CATALOG if item.ollama_tag == "qwen3:8b")
    assert classify_fit(model, hardware) == spec["fit"]


def test_api_hardware_returns_recommendations(sample_workspace: Path, tmp_path: Path) -> None:
    settings = load_settings(workspace=sample_workspace, runs_dir=tmp_path / "runs")
    with TestClient(create_app(settings)) as client:
        response = client.get("/api/hardware")
        html = client.get("/").text
        script = client.get("/static/app.js").text
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["hardware"]["cpu_name"]
    assert "ram_total_gb" in payload["hardware"]
    assert "gpus" in payload["hardware"]
    assert payload["tier_label"]
    assert payload["summary"]
    assert payload["recommendations"]
    assert payload["top_pick"]["ollama_tag"]
    assert payload["top_pick"]["pull_command"].startswith("ollama pull ")
    assert "Hardware &amp; Models" in html
    assert "Install" in script


def test_cli_hardware_json_output() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["hardware", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["hardware"]["cpu_name"]
    assert payload["recommendations"]
    assert payload["top_pick"]["recommended"] is True
    assert payload["hardware_summary"]
