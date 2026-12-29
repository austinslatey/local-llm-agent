"""Local sandbox: cwd jail, timeouts, env scrubbing, and POSIX resource limits."""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

from local_agent.sandbox.base import (
    Availability,
    SandboxRequest,
    SandboxResult,
    clip_output,
    jail_workdir,
    scrub_env,
)


class LocalBackend:
    name = "local"

    def available(self) -> Availability:
        detail = "cwd jail, timeout, output cap, env scrub"
        if os.name != "nt":
            detail += ", POSIX rlimits"
            if shutil.which("unshare"):
                detail += ", optional network unshare"
        else:
            detail += ", Windows process group + timeout"
        return Availability(name=self.name, available=True, detail=detail)

    def run(self, request: SandboxRequest) -> SandboxResult:
        workdir = jail_workdir(request.workdir)
        command = [str(part) for part in request.command]
        if not command:
            return SandboxResult(
                ok=False,
                backend=self.name,
                exit_code=None,
                stdout="",
                stderr="",
                error="Command must not be empty.",
            )
        env = scrub_env(os.environ, request.env)
        isolated = False
        launch = command
        if (
            os.name != "nt"
            and not request.limits.network
            and shutil.which("unshare")
            and _unshare_works()
        ):
            launch = ["unshare", "--net", "--", *command]
            isolated = True
        kwargs: dict = {
            "cwd": str(workdir),
            "env": env,
            "capture_output": True,
            "text": True,
            "timeout": max(1.0, float(request.limits.timeout_seconds)),
            "encoding": "utf-8",
            "errors": "replace",
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            kwargs["preexec_fn"] = _posix_limits(request)
        try:
            completed = subprocess.run(launch, **kwargs)
        except subprocess.TimeoutExpired as exc:
            stdout = clip_output(_decode(exc.stdout), request.limits.max_output_bytes)
            stderr = clip_output(_decode(exc.stderr), request.limits.max_output_bytes)
            return SandboxResult(
                ok=False,
                backend=self.name,
                exit_code=None,
                stdout=stdout,
                stderr=stderr,
                timed_out=True,
                error=f"Timed out after {request.limits.timeout_seconds}s.",
                isolated=isolated,
            )
        except OSError as exc:
            return SandboxResult(
                ok=False,
                backend=self.name,
                exit_code=None,
                stdout="",
                stderr="",
                error=str(exc),
                isolated=isolated,
            )
        stdout = clip_output(completed.stdout or "", request.limits.max_output_bytes)
        stderr = clip_output(completed.stderr or "", request.limits.max_output_bytes)
        return SandboxResult(
            ok=completed.returncode == 0,
            backend=self.name,
            exit_code=completed.returncode,
            stdout=stdout,
            stderr=stderr,
            isolated=isolated or os.name != "nt",
        )


def _decode(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _posix_limits(request: SandboxRequest):
    def _apply() -> None:
        try:
            import resource
        except ImportError:
            return
        cpu = max(1, int(request.limits.cpu_seconds))
        with contextlib.suppress(ValueError, OSError):
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
        # CPython maps a large virtual address space, so RLIMIT_AS is opt-in via a later profile.
        with contextlib.suppress(ValueError, OSError, AttributeError):
            resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
        with contextlib.suppress(OSError):
            os.chdir(str(Path(request.workdir).resolve()))

    return _apply


def _unshare_works() -> bool:
    try:
        completed = subprocess.run(
            ["unshare", "--net", "--", sys.executable, "-c", "print('ok')"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0 and "ok" in (completed.stdout or "")
