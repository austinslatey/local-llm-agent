"""Placeholder backends that keep the sandbox interface stable."""

from __future__ import annotations

from local_agent.sandbox.base import Availability, SandboxRequest, SandboxResult


class _UnavailableBackend:
    name = "stub"
    hint = "This backend is not configured yet."

    def available(self) -> Availability:
        return Availability(name=self.name, available=False, detail=self.hint)

    def run(self, request: SandboxRequest) -> SandboxResult:
        return SandboxResult(
            ok=False,
            backend=self.name,
            exit_code=None,
            stdout="",
            stderr="",
            error=self.hint,
        )


class SshBackend(_UnavailableBackend):
    name = "ssh"
    hint = "SSH sandbox is stubbed. Set a later SSH backend config to enable remote isolation."


class SingularityBackend(_UnavailableBackend):
    name = "singularity"
    hint = "Singularity/Apptainer backend is stubbed behind the sandbox interface."


class ModalBackend(_UnavailableBackend):
    name = "modal"
    hint = "Modal backend is stubbed. Local and Docker remain the working isolation options."
