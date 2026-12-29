"""Vision / image understanding via a local OpenAI-compatible or Ollama model."""

from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any

import httpx

from local_agent.config import Settings, load_settings


def describe_image(
    path: str | Path,
    *,
    prompt: str = "Describe this image in a few sentences.",
    settings: Settings | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    current = settings or load_settings()
    model = (os.environ.get("LOCAL_AGENT_VISION_MODEL") or current.model).strip()
    raw = image_path.read_bytes()
    encoded = base64.b64encode(raw).decode("ascii")
    if current.provider == "ollama":
        return _ollama(current, model, prompt, encoded, client)
    return _openai_compatible(current, model, prompt, encoded, image_path.suffix, client)


def _ollama(
    settings: Settings,
    model: str,
    prompt: str,
    encoded: str,
    client: httpx.Client | None,
) -> dict[str, Any]:
    base = settings.base_url[:-3] if settings.base_url.endswith("/v1") else settings.base_url
    payload = {"model": model, "prompt": prompt, "images": [encoded], "stream": False}
    data = _post(f"{base}/api/generate", payload, client)
    text = str(data.get("response") or "").strip()
    if text:
        return {"ok": True, "engine": "ollama", "model": model, "text": text}
    hosted = _hosted_fallback(prompt, encoded)
    if hosted:
        return hosted
    return {"ok": False, "engine": "ollama", "error": "Vision model returned no text."}


def _openai_compatible(
    settings: Settings,
    model: str,
    prompt: str,
    encoded: str,
    suffix: str,
    client: httpx.Client | None,
) -> dict[str, Any]:
    mime = "image/png" if suffix.lower() == ".png" else "image/jpeg"
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
                ],
            }
        ],
    }
    data = _post(f"{settings.base_url}/chat/completions", payload, client, api_key=settings.api_key)
    choices = data.get("choices") or []
    text = ""
    if choices:
        text = str(((choices[0] or {}).get("message") or {}).get("content") or "").strip()
    if text:
        return {"ok": True, "engine": settings.provider, "model": model, "text": text}
    hosted = _hosted_fallback(prompt, encoded)
    if hosted:
        return hosted
    return {"ok": False, "engine": settings.provider, "error": "Vision model returned no text."}


def _hosted_fallback(prompt: str, encoded: str) -> dict[str, Any] | None:
    url = (os.environ.get("LOCAL_AGENT_VISION_API_URL") or "").strip()
    key = (os.environ.get("LOCAL_AGENT_VISION_API_KEY") or "").strip()
    if not url or not key:
        return None
    data = _post(url, {"prompt": prompt, "image": encoded}, None, api_key=key)
    text = str(data.get("text") or data.get("response") or "").strip()
    if not text:
        return None
    return {"ok": True, "engine": "hosted", "text": text}


def _post(
    url: str,
    payload: dict[str, Any],
    client: httpx.Client | None,
    api_key: str | None = None,
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    own = client or httpx.Client(timeout=60.0)
    close = client is None
    try:
        response = own.post(url, json=payload, headers=headers)
        response.raise_for_status()
        data = response.json()
    except Exception as exc:  # noqa: BLE001 - caller decides fallback
        return {"error": str(exc)}
    finally:
        if close:
            own.close()
    return data if isinstance(data, dict) else {}
