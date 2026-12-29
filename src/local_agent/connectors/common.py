"""Shared helpers for optional chat connectors."""

from __future__ import annotations

import os
from typing import Any


def env_set(name: str) -> set[str]:
    raw = os.environ.get(name) or ""
    return {item.strip() for item in raw.split(",") if item.strip()}


def env_text(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def allowed(chat_id: str, allow_list: set[str]) -> bool:
    if not allow_list:
        return True
    return str(chat_id) in allow_list


def status_payload(
    name: str,
    *,
    configured: bool,
    running: bool,
    allow_list: set[str],
    error: str | None,
    mode: str,
    detail: str = "",
) -> dict[str, Any]:
    return {
        "name": name,
        "configured": configured,
        "running": running,
        "allowed_chats": sorted(allow_list),
        "error": error,
        "mode": mode,
        "detail": detail,
    }
