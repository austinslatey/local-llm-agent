"""Persistent agent identity, separate from any chat or tool session."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from local_agent.datadir import ensure_data_layout, identity_path
from local_agent.tracing import utc_now

DEFAULT_AGENT_NAME = "Local Agent"


@dataclass(slots=True)
class AgentIdentity:
    agent_id: str
    name: str
    created_at: str
    preferences: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_identity(data_dir: Path | None = None) -> AgentIdentity:
    root = ensure_data_layout(data_dir)
    path = identity_path(root)
    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = {}
        if isinstance(payload, dict) and payload.get("agent_id"):
            return AgentIdentity(
                agent_id=str(payload["agent_id"]),
                name=str(payload.get("name") or DEFAULT_AGENT_NAME),
                created_at=str(payload.get("created_at") or utc_now()),
                preferences=dict(payload.get("preferences") or {}),
            )
    identity = AgentIdentity(
        agent_id=str(uuid.uuid4()),
        name=DEFAULT_AGENT_NAME,
        created_at=utc_now(),
        preferences={},
    )
    save_identity(identity, root)
    return identity


def save_identity(identity: AgentIdentity, data_dir: Path | None = None) -> Path:
    root = ensure_data_layout(data_dir)
    path = identity_path(root)
    path.write_text(json.dumps(identity.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
