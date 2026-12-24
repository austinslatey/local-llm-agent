"""Parse tool calls from native OpenAI payloads or assistant text fallbacks."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from local_agent.llm import ToolCall

_TOOL_CALL_TAG = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_JSON_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL | re.IGNORECASE)


def _as_tool_call(payload: Any, index: int) -> ToolCall | None:
    if not isinstance(payload, dict):
        return None
    name = payload.get("name") or payload.get("tool") or payload.get("function")
    if isinstance(name, dict):
        nested_args = name.get("arguments") or name.get("parameters") or name.get("args")
        name = name.get("name")
        payload = {**payload, "arguments": payload.get("arguments", nested_args)}
    if not isinstance(name, str) or not name.strip():
        return None
    arguments = (
        payload.get("arguments")
        if "arguments" in payload
        else payload.get("args", payload.get("parameters", payload.get("input", {})))
    )
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {"_raw": arguments}
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        arguments = {"value": arguments}
    call_id = str(payload.get("id") or f"fallback_{index}_{uuid.uuid4().hex[:8]}")
    return ToolCall(id=call_id, name=name.strip(), arguments=arguments)


def _extract_json_values(text: str) -> list[Any]:
    values: list[Any] = []
    decoder = json.JSONDecoder()
    index = 0
    while index < len(text):
        start_obj = text.find("{", index)
        start_arr = text.find("[", index)
        starts = [pos for pos in (start_obj, start_arr) if pos != -1]
        if not starts:
            break
        start = min(starts)
        try:
            value, offset = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            index = start + 1
            continue
        values.append(value)
        index = start + offset
    return values


def parse_fallback_tool_calls(content: str) -> list[ToolCall]:
    """Extract tool calls from assistant text when a local model skips `tool_calls`."""
    if not content or not content.strip():
        return []

    candidates: list[Any] = []
    for match in _TOOL_CALL_TAG.finditer(content):
        blob = match.group(1).strip()
        try:
            candidates.append(json.loads(blob))
        except json.JSONDecodeError:
            candidates.extend(_extract_json_values(blob))

    if not candidates:
        for match in _JSON_FENCE.finditer(content):
            try:
                candidates.append(json.loads(match.group(1)))
            except json.JSONDecodeError:
                continue

    if not candidates:
        stripped = content.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                candidates.append(json.loads(stripped))
            except json.JSONDecodeError:
                candidates.extend(_extract_json_values(stripped))
        elif '"name"' in stripped or '"tool"' in stripped:
            candidates.extend(_extract_json_values(stripped))

    calls: list[ToolCall] = []
    for item in candidates:
        if isinstance(item, list):
            for nested in item:
                parsed = _as_tool_call(nested, len(calls))
                if parsed:
                    calls.append(parsed)
        else:
            parsed = _as_tool_call(item, len(calls))
            if parsed:
                calls.append(parsed)
    return calls


def normalize_tool_calls(
    native_calls: list[ToolCall],
    content: str,
) -> tuple[list[ToolCall], bool]:
    """Return tool calls and whether they came from the text fallback parser."""
    if native_calls:
        return native_calls, False
    fallback = parse_fallback_tool_calls(content)
    return fallback, bool(fallback)
