"""Modal sandbox backend. Optional `modal` package; mocked in tests."""

from __future__ import annotations

import os
from typing import Any

from local_agent.sandbox.base import (
    Availability,
    SandboxRequest,
    SandboxResult,
    clip_output,
    jail_workdir,
)


class ModalBackend:
    name = "modal"

    def __init__(self, runner: Any = None) -> None:
        self._runner = runner

    def available(self) -> Availability:
        if self._runner is not None:
            return Availability(name=self.name, available=True, detail="Modal runner injected.")
        if not (os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET")):
            return Availability(
                name=self.name,
                available=False,
                detail="Set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET to enable Modal.",
            )
        try:
            import modal  # noqa: F401
        except ImportError:
            return Availability(name=self.name, available=False, detail="The optional modal package is not installed.")
        return Availability(name=self.name, available=True, detail="Modal credentials present.")

    def run(self, request: SandboxRequest) -> SandboxResult:
        status = self.available()
        if not status.available:
            return SandboxResult(False, self.name, None, "", "", error=status.detail)
        jail_workdir(request.workdir)
        if self._runner is not None:
            payload = self._runner(request)
            return SandboxResult(
                ok=bool(payload.get("ok")),
                backend=self.name,
                exit_code=payload.get("exit_code"),
                stdout=clip_output(str(payload.get("stdout") or ""), request.limits.max_output_bytes),
                stderr=clip_output(str(payload.get("stderr") or ""), request.limits.max_output_bytes),
                isolated=True,
                error=payload.get("error"),
            )
        try:
            import modal
        except ImportError as exc:
            return SandboxResult(False, self.name, None, "", "", error=str(exc))
        try:
            app = modal.App.lookup("local-agent-sandbox", create_if_missing=True)
            image = modal.Image.debian_slim()
            function = app.function(image=image, timeout=int(request.limits.timeout_seconds) + 5)(
                lambda command: _run_remote(command)
            )
            with app.run():
                payload = function.remote([str(part) for part in request.command])
        except Exception as exc:  # noqa: BLE001 - surface Modal failures to the caller
            return SandboxResult(False, self.name, None, "", "", error=str(exc), isolated=True)
        return SandboxResult(
            ok=int(payload.get("exit_code") or 1) == 0,
            backend=self.name,
            exit_code=payload.get("exit_code"),
            stdout=clip_output(str(payload.get("stdout") or ""), request.limits.max_output_bytes),
            stderr=clip_output(str(payload.get("stderr") or ""), request.limits.max_output_bytes),
            isolated=True,
        )


def _run_remote(command: list[str]) -> dict[str, Any]:
    import subprocess

    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    return {"exit_code": completed.returncode, "stdout": completed.stdout, "stderr": completed.stderr}
