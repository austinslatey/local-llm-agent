"""Singularity/Apptainer sandbox backend."""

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

DEFAULT_IMAGE = os.environ.get("LOCAL_AGENT_SINGULARITY_IMAGE") or "docker://python:3.12-slim"


class SingularityBackend:
    name = "singularity"

    def available(self) -> Availability:
        binary = _binary()
        if not binary:
            return Availability(
                name=self.name,
                available=False,
                detail="Singularity or Apptainer is not installed.",
            )
        return Availability(name=self.name, available=True, detail=f"{binary} ready ({DEFAULT_IMAGE}).")

    def run(self, request: SandboxRequest) -> SandboxResult:
        status = self.available()
        if not status.available:
            return SandboxResult(False, self.name, None, "", "", error=status.detail)
        binary = _binary() or "singularity"
        workdir = jail_workdir(request.workdir)
        image = request.env.get("LOCAL_AGENT_SINGULARITY_IMAGE") or DEFAULT_IMAGE
        launch = [
            binary,
            "exec",
            "--contain",
            "--cleanenv",
            "--no-home",
            "--net",
            "--network",
            "none" if not request.limits.network else "bridge",
            "-B",
            f"{workdir}:/work",
            "--pwd",
            "/work",
            image,
            *[str(part) for part in request.command],
        ]
        try:
            completed = subprocess.run(
                launch,
                capture_output=True,
                text=True,
                timeout=max(1.0, float(request.limits.timeout_seconds) + 8),
                encoding="utf-8",
                errors="replace",
                check=False,
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(False, self.name, None, "", "", timed_out=True, error="Singularity timed out.", isolated=True)
        except OSError as exc:
            return SandboxResult(False, self.name, None, "", "", error=str(exc))
        return SandboxResult(
            ok=completed.returncode == 0,
            backend=self.name,
            exit_code=completed.returncode,
            stdout=clip_output(completed.stdout or "", request.limits.max_output_bytes),
            stderr=clip_output(completed.stderr or "", request.limits.max_output_bytes),
            isolated=True,
            error=None if completed.returncode == 0 else (completed.stderr or "Singularity run failed")[:400],
        )


def _binary() -> str | None:
    return shutil.which("apptainer") or shutil.which("singularity")
