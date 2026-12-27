"""Estimate context-window use and compact older chat turns."""

from __future__ import annotations

import json
from typing import Any

from local_agent.llm import ChatModel

DEFAULT_CONTEXT_WINDOW = 8192
DEFAULT_COMPACT_RATIO = 0.85
KEEP_RECENT_TURNS = 4
SUMMARY_PREFIX = "[Earlier conversation summary]"
SUMMARY_PROMPT = (
    "Summarize the earlier conversation for a local assistant. Keep names, decisions, "
    "open tasks, file paths, email subjects, and unanswered questions. Write a concise "
    "plain-text summary of at most 250 words. Do not call tools."
)

CONTEXT_WINDOWS = {
    "auto": 8192,
    "4k": 4096,
    "8k": 8192,
    "16k": 16384,
    "32k": 32768,
    "64k": 65536,
    "128k": 131072,
    "256k": 262144,
}


def estimate_tokens(text: str | None) -> int:
    raw = text or ""
    if not raw:
        return 0
    return max(1, (len(raw) + 3) // 4)


def default_compact_at(context_window: int) -> int:
    window = max(1024, int(context_window or DEFAULT_CONTEXT_WINDOW))
    return max(256, int(window * DEFAULT_COMPACT_RATIO))


def resolve_context_window(value: int | str | None) -> int:
    if value is None or value == "":
        return DEFAULT_CONTEXT_WINDOW
    if isinstance(value, str):
        key = value.strip().lower().replace(" ", "")
        if key in CONTEXT_WINDOWS:
            return CONTEXT_WINDOWS[key]
        if key.endswith("k") and key[:-1].isdigit():
            return max(1024, int(key[:-1]) * 1024)
        if key.isdigit():
            return max(1024, int(key))
        return DEFAULT_CONTEXT_WINDOW
    return max(1024, int(value))


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if content is None:
        text = ""
    elif isinstance(content, str):
        text = content
    else:
        text = json.dumps(content, ensure_ascii=False)
    tool_calls = message.get("tool_calls")
    if tool_calls:
        text = f"{text}\n{json.dumps(tool_calls, ensure_ascii=False)}"
    return text


def estimate_breakdown(
    *,
    system_prompt: str = "",
    tools: list[dict[str, Any]] | None = None,
    messages: list[dict[str, Any]] | None = None,
    prompt: str = "",
    context_window: int = DEFAULT_CONTEXT_WINDOW,
    compact_at_tokens: int | None = None,
    usage: dict[str, int] | None = None,
) -> dict[str, Any]:
    window = resolve_context_window(context_window)
    threshold = int(compact_at_tokens or default_compact_at(window))
    system_tokens = estimate_tokens(system_prompt)
    tools_tokens = estimate_tokens(json.dumps(tools or [], ensure_ascii=False) if tools else "")
    conversation_tokens = estimate_tokens(prompt)
    tool_tokens = 0
    for message in messages or []:
        role = str(message.get("role") or "")
        tokens = estimate_tokens(_message_text(message))
        if role == "system":
            if (message.get("content") or "") != system_prompt:
                system_tokens += tokens
        elif role == "tool":
            tool_tokens += tokens
        elif role in {"user", "assistant"}:
            conversation_tokens += tokens
        else:
            conversation_tokens += tokens
    estimated = system_tokens + tools_tokens + conversation_tokens + tool_tokens
    used = estimated
    if usage and int(usage.get("prompt_tokens") or 0) > 0:
        used = max(estimated, int(usage.get("total_tokens") or usage.get("prompt_tokens") or 0))
    free = max(0, window - used)
    pct = round((threshold / window) * 100) if window else 85
    return {
        "window": window,
        "used": used,
        "estimated": estimated,
        "free": free,
        "compact_at_tokens": threshold,
        "compact_pct": pct,
        "system_prompt": system_tokens,
        "tools": tools_tokens,
        "conversation": conversation_tokens,
        "tool_results": tool_tokens,
        "will_compact": used >= threshold,
        "label": f"about {_format_tokens(used)} of {_format_tokens(window)}",
    }


def _format_tokens(value: int) -> str:
    if value >= 1000:
        scaled = value / 1000
        text = f"{scaled:.1f}".rstrip("0").rstrip(".")
        return f"{text}K"
    return str(value)


def _turn_pairs(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    pairs: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for message in messages:
        role = str(message.get("role") or "")
        if role == "system":
            continue
        if role == "user" and current:
            pairs.append(current)
            current = [message]
        else:
            current.append(message)
    if current:
        pairs.append(current)
    return pairs


def fallback_summary(messages: list[dict[str, Any]]) -> str:
    lines = [SUMMARY_PREFIX]
    for message in messages:
        role = str(message.get("role") or "note")
        text = " ".join(_message_text(message).split())
        if not text:
            continue
        clipped = text if len(text) <= 180 else text[:177] + "..."
        lines.append(f"- {role}: {clipped}")
        if len(lines) >= 12:
            break
    if len(lines) == 1:
        lines.append("- Earlier turns were compacted to stay inside the context window.")
    return "\n".join(lines)


def summarize_messages(model: ChatModel | None, messages: list[dict[str, Any]]) -> str:
    transcript = []
    for message in messages:
        role = str(message.get("role") or "note")
        text = _message_text(message).strip()
        if text:
            transcript.append(f"{role}: {text}")
    blob = "\n".join(transcript).strip()
    if model is not None and blob:
        try:
            response = model.complete(
                [
                    {"role": "system", "content": SUMMARY_PROMPT},
                    {"role": "user", "content": blob[:12000]},
                ]
            )
            text = (response.content or "").strip()
            if text:
                if not text.startswith(SUMMARY_PREFIX):
                    text = f"{SUMMARY_PREFIX}\n{text}"
                return text
        except Exception:  # noqa: BLE001 - deterministic fallback keeps the run going
            pass
    return fallback_summary(messages)


def compact_messages(
    messages: list[dict[str, Any]],
    *,
    model: ChatModel | None = None,
    keep_recent: int = KEEP_RECENT_TURNS,
) -> tuple[list[dict[str, Any]], str]:
    system = [item for item in messages if item.get("role") == "system"]
    rest = [item for item in messages if item.get("role") != "system"]
    pairs = _turn_pairs(rest)
    if len(pairs) <= keep_recent:
        return messages, ""
    older = [item for pair in pairs[:-keep_recent] for item in pair]
    recent = [item for pair in pairs[-keep_recent:] for item in pair]
    summary = summarize_messages(model, older)
    compacted = [*system, {"role": "assistant", "content": summary}, *recent]
    return compacted, summary


def compact_history(
    history: list[dict[str, Any]] | None,
    *,
    model: ChatModel | None = None,
    keep_recent: int = KEEP_RECENT_TURNS,
) -> tuple[list[dict[str, str]], str]:
    cleaned: list[dict[str, Any]] = []
    for item in history or []:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "")
        content = str(item.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            cleaned.append({"role": role, "content": content})
    compacted, summary = compact_messages(cleaned, model=model, keep_recent=keep_recent)
    history_out = [
        {"role": str(item["role"]), "content": str(item.get("content") or "")}
        for item in compacted
        if item.get("role") in {"user", "assistant"}
    ]
    return history_out, summary


def should_compact(
    breakdown: dict[str, Any],
    messages: list[dict[str, Any]],
    *,
    keep_recent: int = KEEP_RECENT_TURNS,
) -> bool:
    if int(breakdown.get("used") or 0) < int(breakdown.get("compact_at_tokens") or 0):
        return False
    pairs = _turn_pairs([item for item in messages if item.get("role") != "system"])
    return len(pairs) > keep_recent
