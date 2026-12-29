"""Docker hardening flags and mocked SSH/Singularity/Modal backends."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from local_agent.sandbox.base import SandboxLimits, SandboxRequest
from local_agent.sandbox.docker import docker_command
from local_agent.sandbox.modal import ModalBackend
from local_agent.sandbox.singularity import SingularityBackend
from local_agent.sandbox.ssh import SshBackend


def test_docker_command_hardening(tmp_path: Path) -> None:
    request = SandboxRequest(command=["python", "-c", "print(1)"], workdir=tmp_path, limits=SandboxLimits())
    launch = docker_command(request)
    joined = " ".join(launch)
    assert "--network none" in joined
    assert "--read-only" in launch
    assert "--cap-drop" in launch
    assert "ALL" in launch
    assert "no-new-privileges" in joined
    assert "65534:65534" in launch
    assert "--memory" in launch
    assert "--pids-limit" in launch


def test_ssh_unavailable_without_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LOCAL_AGENT_SSH_HOST", raising=False)
    status = SshBackend().available()
    assert status.available is False


def test_ssh_runs_mocked_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_AGENT_SSH_HOST", "example.internal")
    monkeypatch.setattr("local_agent.sandbox.ssh.shutil.which", lambda name: "/usr/bin/ssh")

    def fake_run(*_args, **_kwargs):
        return subprocess.CompletedProcess(["ssh"], 0, "remote-ok\n", "")

    monkeypatch.setattr("local_agent.sandbox.ssh.subprocess.run", fake_run)
    result = SshBackend().run(SandboxRequest(command=["echo", "hi"], workdir=tmp_path))
    assert result.ok is True
    assert "remote-ok" in result.stdout
    assert result.isolated is True


def test_singularity_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("local_agent.sandbox.singularity._binary", lambda: "apptainer")

    def fake_run(*_args, **_kwargs):
        return subprocess.CompletedProcess(["apptainer"], 0, "sing-ok\n", "")

    monkeypatch.setattr("local_agent.sandbox.singularity.subprocess.run", fake_run)
    backend = SingularityBackend()
    assert backend.available().available is True
    result = backend.run(SandboxRequest(command=["python", "-V"], workdir=tmp_path))
    assert result.ok is True
    assert "sing-ok" in result.stdout


def test_modal_injected_runner(tmp_path: Path) -> None:
    backend = ModalBackend(runner=lambda request: {"ok": True, "exit_code": 0, "stdout": "modal-ok", "stderr": ""})
    result = backend.run(SandboxRequest(command=["true"], workdir=tmp_path))
    assert result.ok is True
    assert "modal-ok" in result.stdout


def test_docker_live_or_skip(tmp_path: Path) -> None:
    from local_agent.sandbox.docker import DockerBackend

    backend = DockerBackend()
    if not backend.available().available:
        pytest.skip("Docker is not available")
    result = backend.run(
        SandboxRequest(
            command=["python", "-c", "print('docker-ok')"],
            workdir=tmp_path,
            limits=SandboxLimits(timeout_seconds=60),
        )
    )
    assert result.backend == "docker"
    if result.ok:
        assert "docker-ok" in result.stdout
