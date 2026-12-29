"""SSH sandbox backend. Optional OpenSSH client; mocked in tests."""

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


class SshBackend:
    name = "ssh"

    def available(self) -> Availability:
        host = (os.environ.get("LOCAL_AGENT_SSH_HOST") or "").strip()
        if not host:
            return Availability(name=self.name, available=False, detail="Set LOCAL_AGENT_SSH_HOST to enable SSH isolation.")
        if not shutil.which("ssh"):
            return Availability(name=self.name, available=False, detail="OpenSSH client is not installed.")
        return Availability(name=self.name, available=True, detail=f"SSH target {host}")

    def run(self, request: SandboxRequest) -> SandboxResult:
        status = self.available()
        if not status.available:
            return SandboxResult(False, self.name, None, "", "", error=status.detail)
        host = (os.environ.get("LOCAL_AGENT_SSH_HOST") or "").strip()
        user = (os.environ.get("LOCAL_AGENT_SSH_USER") or "").strip()
        remote_dir = (os.environ.get("LOCAL_AGENT_SSH_WORKDIR") or "/tmp/local-agent-sandbox").strip()
        target = f"{user}@{host}" if user else host
        workdir = jail_workdir(request.workdir)
        remote_cmd = " ".join(_quote(part) for part in request.command)
        launch = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=accept-new",
            target,
            f"mkdir -p {_quote(remote_dir)} && cd {_quote(remote_dir)} && {remote_cmd}",
        ]
        try:
            completed = subprocess.run(
                launch,
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=max(1.0, float(request.limits.timeout_seconds) + 5),
                encoding="utf-8",
                errors="replace",
                check=False,
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(False, self.name, None, "", "", timed_out=True, error="SSH command timed out.", isolated=True)
        except OSError as exc:
            return SandboxResult(False, self.name, None, "", "", error=str(exc))
        return SandboxResult(
            ok=completed.returncode == 0,
            backend=self.name,
            exit_code=completed.returncode,
            stdout=clip_output(completed.stdout or "", request.limits.max_output_bytes),
            stderr=clip_output(completed.stderr or "", request.limits.max_output_bytes),
            isolated=True,
            error=None if completed.returncode == 0 else (completed.stderr or "SSH run failed")[:400],
        )


def _quote(value: str) -> str:
    return "'" + str(value).replace("'", "'\"'\"'") + "'"
