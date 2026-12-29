"""Choose the lightest available sandbox backend and run commands."""

from __future__ import annotations

import uuid
from pathlib import Path

from local_agent.datadir import sandbox_work_dir
from local_agent.sandbox.base import (
    SandboxLimits,
    SandboxRequest,
    SandboxResult,
    get_backend,
    list_backends,
)


class SandboxManager:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir

    def backends(self) -> list[dict]:
        return list_backends()

    def run(
        self,
        command: list[str],
        *,
        backend: str = "local",
        workdir: Path | None = None,
        limits: SandboxLimits | None = None,
        env: dict[str, str] | None = None,
    ) -> SandboxResult:
        chosen = (backend or "local").strip().lower()
        impl = get_backend(chosen)
        status = impl.available()
        if not status.available:
            if chosen != "local":
                fallback = get_backend("local")
                result = fallback.run(
                    SandboxRequest(
                        command=command,
                        workdir=workdir or sandbox_work_dir(self.data_dir, uuid.uuid4().hex[:10]),
                        limits=limits or SandboxLimits(),
                        env=env or {},
                        backend="local",
                    )
                )
                result.error = (
                    f"{status.detail} Fell back to the local sandbox. "
                    + (result.error or "")
                ).strip()
                return result
            return SandboxResult(
                ok=False,
                backend=chosen,
                exit_code=None,
                stdout="",
                stderr="",
                error=status.detail,
            )
        request = SandboxRequest(
            command=command,
            workdir=workdir or sandbox_work_dir(self.data_dir, uuid.uuid4().hex[:10]),
            limits=limits or SandboxLimits(),
            env=env or {},
            backend=chosen,
        )
        return impl.run(request)
