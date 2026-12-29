"""Local sandbox execution and unavailable optional backends."""

from __future__ import annotations

import sys
from pathlib import Path

from local_agent.sandbox.base import SandboxLimits, get_backend, list_backends
from local_agent.sandbox.manager import SandboxManager


def test_local_sandbox_runs_python(tmp_path: Path) -> None:
    manager = SandboxManager(tmp_path)
    result = manager.run(
        [sys.executable, "-c", "print('sandboxed')"],
        backend="local",
        workdir=tmp_path / "work",
        limits=SandboxLimits(timeout_seconds=10),
    )
    assert result.ok is True
    assert "sandboxed" in result.stdout
    assert result.backend == "local"


def test_local_sandbox_times_out(tmp_path: Path) -> None:
    manager = SandboxManager(tmp_path)
    result = manager.run(
        [sys.executable, "-c", "import time; time.sleep(5)"],
        backend="local",
        workdir=tmp_path / "slow",
        limits=SandboxLimits(timeout_seconds=1, cpu_seconds=5),
    )
    assert result.ok is False
    assert result.timed_out is True


def test_optional_backends_report_availability() -> None:
    names = {item["name"] for item in list_backends()}
    assert names == {"local", "docker", "ssh", "singularity", "modal"}
    assert get_backend("local").available().available is True
    ssh = get_backend("ssh").available()
    assert ssh.available is False
    docker = get_backend("docker").available()
    assert docker.name == "docker"


def test_missing_docker_falls_back_to_local(tmp_path: Path) -> None:
    manager = SandboxManager(tmp_path)
    docker = get_backend("docker").available()
    result = manager.run(
        [sys.executable, "-c", "print('fallback')"],
        backend="docker",
        workdir=tmp_path / "docker-fallback",
    )
    if docker.available:
        # Docker may still fail if the image is missing; either outcome is acceptable.
        assert result.backend in {"docker", "local"}
    else:
        assert result.backend == "local"
        assert "fallback" in result.stdout
        assert result.error
