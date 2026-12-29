"""Sandbox backend protocol and shared request/result types."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass(slots=True)
class SandboxLimits:
    timeout_seconds: float = 30.0
    memory_mb: int = 512
    cpu_seconds: int = 20
    network: bool = False
    max_output_bytes: int = 64_000


@dataclass(slots=True)
class SandboxRequest:
    command: list[str]
    workdir: Path
    limits: SandboxLimits = field(default_factory=SandboxLimits)
    env: dict[str, str] = field(default_factory=dict)
    backend: str = "local"


@dataclass(slots=True)
class SandboxResult:
    ok: bool
    backend: str
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    error: str | None = None
    isolated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Availability:
    name: str
    available: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SandboxBackend(Protocol):
    name: str

    def available(self) -> Availability: ...

    def run(self, request: SandboxRequest) -> SandboxResult: ...


SECRET_ENV_MARKERS = (
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "API_KEY",
    "APIKEY",
    "AUTH",
    "CREDENTIAL",
)


def scrub_env(base: dict[str, str] | None = None, extra: dict[str, str] | None = None) -> dict[str, str]:
    source = dict(base or {})
    cleaned: dict[str, str] = {}
    for key, value in source.items():
        upper = key.upper()
        if any(marker in upper for marker in SECRET_ENV_MARKERS):
            continue
        cleaned[key] = value
    cleaned.setdefault("PYTHONUTF8", "1")
    cleaned.setdefault("PYTHONIOENCODING", "utf-8")
    if extra:
        cleaned.update(extra)
    return cleaned


def clip_output(text: str, limit: int) -> str:
    raw = text or ""
    encoded = raw.encode("utf-8", errors="replace")
    if len(encoded) <= limit:
        return raw
    clipped = encoded[:limit].decode("utf-8", errors="ignore")
    return clipped + "\n...[truncated]..."


def jail_workdir(workdir: Path) -> Path:
    resolved = Path(workdir).resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def get_backend(name: str) -> SandboxBackend:
    from local_agent.sandbox.docker import DockerBackend
    from local_agent.sandbox.local import LocalBackend
    from local_agent.sandbox.modal import ModalBackend
    from local_agent.sandbox.singularity import SingularityBackend
    from local_agent.sandbox.ssh import SshBackend

    mapping: dict[str, SandboxBackend] = {
        "local": LocalBackend(),
        "docker": DockerBackend(),
        "ssh": SshBackend(),
        "singularity": SingularityBackend(),
        "modal": ModalBackend(),
    }
    key = (name or "local").strip().lower()
    if key not in mapping:
        raise ValueError(f"Unknown sandbox backend {name!r}. Choose: {', '.join(mapping)}")
    return mapping[key]


def list_backends() -> list[dict[str, Any]]:
    names = ("local", "docker", "ssh", "singularity", "modal")
    return [get_backend(name).available().to_dict() for name in names]
