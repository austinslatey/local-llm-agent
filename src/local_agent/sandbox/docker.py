"""Docker sandbox backend. Degrades cleanly when Docker is not installed."""

from __future__ import annotations

import os
import shutil
import subprocess

from local_agent.sandbox.base import (
    Availability,
    SandboxRequest,
    SandboxResult,
    clip_output,
    jail_workdir,
)

DEFAULT_IMAGE = os.environ.get("LOCAL_AGENT_DOCKER_IMAGE") or "python:3.12-slim"


class DockerBackend:
    name = "docker"

    def available(self) -> Availability:
        docker = shutil.which("docker")
        if not docker:
            return Availability(name=self.name, available=False, detail="Docker CLI is not installed.")
        try:
            completed = subprocess.run(
                [docker, "info"],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return Availability(name=self.name, available=False, detail=f"Docker is not reachable: {exc}")
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "docker info failed").strip()
            return Availability(name=self.name, available=False, detail=detail[:240])
        return Availability(name=self.name, available=True, detail=f"Docker daemon ready ({DEFAULT_IMAGE}).")

    def run(self, request: SandboxRequest) -> SandboxResult:
        status = self.available()
        if not status.available:
            return SandboxResult(
                ok=False,
                backend=self.name,
                exit_code=None,
                stdout="",
                stderr="",
                error=status.detail,
            )
        launch = docker_command(request)
        try:
            completed = subprocess.run(
                launch,
                capture_output=True,
                text=True,
                timeout=max(1.0, float(request.limits.timeout_seconds) + 5),
                encoding="utf-8",
                errors="replace",
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return SandboxResult(
                ok=False,
                backend=self.name,
                exit_code=None,
                stdout=clip_output(_decode(exc.stdout), request.limits.max_output_bytes),
                stderr=clip_output(_decode(exc.stderr), request.limits.max_output_bytes),
                timed_out=True,
                error=f"Timed out after {request.limits.timeout_seconds}s.",
                isolated=True,
            )
        except OSError as exc:
            return SandboxResult(
                ok=False,
                backend=self.name,
                exit_code=None,
                stdout="",
                stderr="",
                error=str(exc),
            )
        return SandboxResult(
            ok=completed.returncode == 0,
            backend=self.name,
            exit_code=completed.returncode,
            stdout=clip_output(completed.stdout or "", request.limits.max_output_bytes),
            stderr=clip_output(completed.stderr or "", request.limits.max_output_bytes),
            isolated=True,
            error=None if completed.returncode == 0 else (completed.stderr or "Docker run failed")[:400],
        )


def docker_command(request: SandboxRequest) -> list[str]:
    workdir = jail_workdir(request.workdir)
    command = [str(part) for part in request.command]
    docker = shutil.which("docker") or "docker"
    image = request.env.get("LOCAL_AGENT_DOCKER_IMAGE") or DEFAULT_IMAGE
    launch = [
        docker,
        "run",
        "--rm",
        "--network",
        "none" if not request.limits.network else "bridge",
        "--memory",
        f"{max(32, int(request.limits.memory_mb))}m",
        "--cpus",
        "1",
        "--pids-limit",
        "64",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--user",
        "65534:65534",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=64m",
        "-v",
        f"{workdir}:/work",
        "-w",
        "/work",
        image,
        *command,
    ]
    return launch


def _decode(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value
