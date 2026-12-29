"""Pluggable sandbox backends for experiment execution."""

from local_agent.sandbox.base import (
    SandboxLimits,
    SandboxRequest,
    SandboxResult,
    get_backend,
    list_backends,
)
from local_agent.sandbox.manager import SandboxManager

__all__ = [
    "SandboxLimits",
    "SandboxManager",
    "SandboxRequest",
    "SandboxResult",
    "get_backend",
    "list_backends",
]
