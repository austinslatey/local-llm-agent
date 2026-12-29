"""Choose a model per task or capability with configurable fallbacks."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from local_agent.config import Settings, load_settings, repo_root


def route_model(
    task: str,
    *,
    capability: str = "chat",
    settings: Settings | None = None,
    rules_path: Path | None = None,
) -> dict[str, Any]:
    current = settings or load_settings()
    rules = _load_rules(rules_path)
    chosen = current.model
    reason = "default configured model"
    lowered = (task or "").lower()
    cap = (capability or "chat").lower()
    for rule in rules:
        match_cap = str(rule.get("capability") or "").lower()
        keywords = [str(item).lower() for item in (rule.get("keywords") or [])]
        if match_cap and match_cap != cap:
            continue
        if keywords and not any(word in lowered for word in keywords):
            continue
        if rule.get("model"):
            chosen = str(rule["model"])
            reason = str(rule.get("reason") or f"matched {match_cap or 'keyword'} rule")
            break
    fallback = str(rules[0].get("fallback") if rules else "") or current.model
    return {
        "ok": True,
        "model": chosen,
        "fallback": fallback,
        "provider": current.provider,
        "capability": cap,
        "reason": reason,
    }


def _load_rules(path: Path | None) -> list[dict[str, Any]]:
    env_path = (os.environ.get("LOCAL_AGENT_ROUTING_FILE") or "").strip()
    candidate = path or (Path(env_path) if env_path else repo_root() / "model_routing.json")
    if not candidate.is_file():
        return [
            {"capability": "vision", "model": os.environ.get("LOCAL_AGENT_VISION_MODEL") or "", "reason": "vision env"},
            {"capability": "code", "keywords": ["python", "code", "bug"], "model": "", "reason": "code keywords"},
        ]
    try:
        payload = json.loads(candidate.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    rules = payload.get("rules") if isinstance(payload, dict) else payload
    return [item for item in (rules or []) if isinstance(item, dict)]
