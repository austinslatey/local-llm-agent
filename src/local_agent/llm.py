"""OpenAI-compatible client for Ollama, LM Studio, and custom local servers."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from openai import OpenAI

from local_agent.config import Settings

_THINK_BLOCK = re.compile(
    r"<(think|thinking|reasoning)>(.*?)</\1>",
    re.DOTALL | re.IGNORECASE,
)
_REASONING_KEYS = ("reasoning", "reasoning_content", "thinking")


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] | None = None
    latency_ms: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None
    reasoning: str = ""


class ChatModel(Protocol):
    model: str

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse: ...


def split_reasoning(content: str | None, extra: str | None = None) -> tuple[str, str]:
    """Separate tagged thinking text from the visible assistant reply."""
    parts: list[str] = []
    extra_text = (extra or "").strip()
    if extra_text:
        parts.append(extra_text)

    def _take(match: re.Match[str]) -> str:
        block = (match.group(2) or "").strip()
        if block:
            parts.append(block)
        return ""

    cleaned = _THINK_BLOCK.sub(_take, content or "")
    reasoning = "\n\n".join(part for part in parts if part)
    return cleaned.strip(), reasoning


def extract_message_reasoning(message: Any) -> str:
    """Read reasoning fields from an OpenAI-compatible chat message."""
    for key in _REASONING_KEYS:
        value = getattr(message, key, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    extra = getattr(message, "model_extra", None)
    if isinstance(extra, dict):
        for key in _REASONING_KEYS:
            value = extra.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    dump: dict[str, Any] = {}
    if hasattr(message, "model_dump"):
        dumped = message.model_dump()
        if isinstance(dumped, dict):
            dump = dumped
    elif isinstance(message, dict):
        dump = message
    for key in _REASONING_KEYS:
        value = dump.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {"_raw": text}
        return parsed if isinstance(parsed, dict) else {"_raw": parsed}
    return {"_raw": raw}


class LocalLLM:
    """Thin wrapper around the OpenAI SDK pointed at a local server."""

    def __init__(self, settings: Settings, *, context_window: int | None = None) -> None:
        self.settings = settings
        self.model = settings.model
        self.context_window = context_window or getattr(settings, "context_window", None)
        self._client = OpenAI(
            base_url=settings.base_url,
            api_key=settings.api_key,
            timeout=settings.timeout_seconds,
        )

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        extra_body = _ollama_extra_body(self.settings, self.context_window)
        if extra_body:
            kwargs["extra_body"] = extra_body
        started = time.perf_counter()
        try:
            response = self._client.chat.completions.create(**kwargs)
        except Exception:
            if extra_body:
                kwargs.pop("extra_body", None)
                response = self._client.chat.completions.create(**kwargs)
            else:
                raise
        latency_ms = (time.perf_counter() - started) * 1000
        choice = response.choices[0]
        message = choice.message
        tool_calls: list[ToolCall] = []
        for index, call in enumerate(message.tool_calls or []):
            function = call.function
            tool_calls.append(
                ToolCall(
                    id=call.id or f"call_{index}",
                    name=function.name,
                    arguments=_parse_arguments(function.arguments),
                )
            )
        usage = None
        if response.usage is not None:
            usage = {
                "prompt_tokens": int(response.usage.prompt_tokens or 0),
                "completion_tokens": int(response.usage.completion_tokens or 0),
                "total_tokens": int(response.usage.total_tokens or 0),
            }
        content, reasoning = split_reasoning(
            message.content or "",
            extract_message_reasoning(message),
        )
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            usage=usage,
            latency_ms=latency_ms,
            finish_reason=choice.finish_reason,
            raw=response.model_dump(),
            reasoning=reasoning,
        )


def _ollama_extra_body(settings: Settings, context_window: int | None) -> dict[str, Any] | None:
    """Forward num_ctx to Ollama. Other providers ignore unknown options unsafely."""
    if not context_window:
        return None
    provider = (settings.provider or "").strip().lower()
    base = (settings.base_url or "").lower()
    if provider != "ollama" and "11434" not in base:
        return None
    return {"options": {"num_ctx": int(context_window)}}


def pull_ollama_model(settings: Settings, model: str) -> dict[str, Any]:
    """Ask a running Ollama server to pull a model tag."""
    tag = (model or "").strip()
    if not tag:
        raise ValueError("Model tag is required.")
    native = settings.base_url.replace("/v1", "").rstrip("/") + "/api/pull"
    try:
        with (
            httpx.Client(timeout=httpx.Timeout(connect=2.0, read=600.0, write=30.0, pool=2.0)) as client,
            client.stream("POST", native, json={"name": tag, "stream": True}) as response,
        ):
            response.raise_for_status()
            last: dict[str, Any] = {}
            for line in response.iter_lines():
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict):
                    last = payload
                    if payload.get("error"):
                        raise RuntimeError(str(payload["error"]))
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Could not pull {tag} from Ollama: {exc}") from exc
    return {"ok": True, "model": tag, "status": last.get("status") or "success", "detail": last}


# Keep UI status checks snappy when a local port is closed. On Windows, a refused
# TCP connect to localhost can otherwise stall for ~2 seconds before failing.
PROBE_TIMEOUT = httpx.Timeout(connect=0.6, read=2.0, write=2.0, pool=0.6)


def probe_server(settings: Settings) -> dict[str, Any]:
    """Check connectivity and list models from an OpenAI-compatible server."""
    headers = {"Authorization": f"Bearer {settings.api_key}"}
    models_url = f"{settings.base_url.rstrip('/')}/models"
    native_ollama = settings.base_url.replace("/v1", "") + "/api/tags"
    result: dict[str, Any] = {
        "ok": False,
        "provider": settings.provider,
        "base_url": settings.base_url,
        "models": [],
        "error": None,
        "hint": None,
    }
    try:
        with httpx.Client(timeout=PROBE_TIMEOUT) as client:
            response = client.get(models_url, headers=headers)
            if response.status_code >= 400 and settings.provider == "ollama":
                response = client.get(native_ollama, headers=headers)
            response.raise_for_status()
            payload = response.json()
    except (httpx.ConnectError, httpx.TimeoutException):
        result["error"] = f"Could not connect to {settings.base_url}"
        result["hint"] = _connect_hint(settings.provider)
        return result
    except Exception as exc:  # noqa: BLE001 - surface any probe failure to the CLI
        result["error"] = str(exc)
        result["hint"] = _connect_hint(settings.provider)
        return result

    models: list[str] = []
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        for item in payload["data"]:
            if isinstance(item, dict) and item.get("id"):
                models.append(str(item["id"]))
    elif isinstance(payload, dict) and isinstance(payload.get("models"), list):
        for item in payload["models"]:
            if isinstance(item, dict):
                name = item.get("name") or item.get("model")
                if name:
                    models.append(str(name))
    result["ok"] = True
    result["models"] = models
    if not models:
        result["hint"] = (
            "The server is reachable but reported no models. "
            "Pull or load a model in Ollama (`ollama pull qwen2.5:7b`) or LM Studio."
        )
    return result


def _connect_hint(provider: str) -> str:
    if provider == "lmstudio":
        return (
            "Start LM Studio, load a model, and enable the local server "
            "(Developer tab → Start Server) on port 1234."
        )
    if provider == "ollama":
        return (
            "Start Ollama (`ollama serve`) and pull a model "
            "(`ollama pull qwen2.5:7b`). Default API: http://localhost:11434."
        )
    return "Confirm the OpenAI-compatible server is running and --base-url is correct."
