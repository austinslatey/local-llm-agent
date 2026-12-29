"""Optional search, browser, vision, TTS, image, and routing tools."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from local_agent.capabilities import CAPABILITY_TOOLS, CapabilityRuntime
from local_agent.runtime import AgentRuntime
from local_agent.tools.browser import browse_page
from local_agent.tools.image import generate_image
from local_agent.tools.routing import route_model
from local_agent.tools.search import web_search
from local_agent.tools.speech import speak_text
from local_agent.tools.vision import describe_image


def test_capability_tools_include_multimodal_names() -> None:
    names = {item["function"]["name"] for item in CAPABILITY_TOOLS}
    assert {"web_search", "browse_page", "describe_image", "speak_text", "generate_image", "route_model"} <= names


def test_searxng_search(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_AGENT_SEARXNG_URL", "http://searx.local")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": [{"title": "Atlas", "url": "https://example.com", "content": "codename"}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    payload = web_search("atlas", client=client)
    assert payload["engine"] == "searxng"
    assert payload["results"][0]["title"] == "Atlas"
    client.close()


def test_browser_falls_back_without_playwright(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "local_agent.tools.browser.fetch_url",
        lambda url: {"title": "Example", "text": "hello page"},
    )
    monkeypatch.setitem(__import__("sys").modules, "playwright", None)
    monkeypatch.setitem(__import__("sys").modules, "playwright.sync_api", None)
    payload = browse_page("https://example.com")
    assert payload["engine"] in {"fetch", "playwright"}
    if payload["engine"] == "fetch":
        assert "hello page" in payload["text"]


def test_vision_uses_ollama(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image = tmp_path / "dot.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    monkeypatch.setenv("LOCAL_AGENT_PROVIDER", "ollama")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"response": "a small image"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    from local_agent.config import load_settings

    settings = load_settings(provider="ollama")
    payload = describe_image(image, settings=settings, client=client)
    assert payload["ok"] is True
    assert "small image" in payload["text"]
    client.close()


def test_speak_text_uses_silent_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("local_agent.tools.speech.PiperTTSEngine.available", lambda self: False)
    monkeypatch.setattr("local_agent.tools.speech.NativeOSTTSEngine.available", lambda self: False)
    monkeypatch.setattr("local_agent.tools.speech.EdgeTTSEngine.available", lambda self: False)
    payload = speak_text("hello", tmp_path / "out.wav")
    assert payload["ok"] is True
    assert Path(payload["path"]).is_file()


def test_generate_image_reports_offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        "local_agent.tools.image.probe_comfyui",
        lambda base_url=None: {"connected": False, "hint": "Start ComfyUI"},
    )
    payload = generate_image("a cat", tmp_path)
    assert payload["ok"] is False
    assert "ComfyUI" in payload["error"]


def test_route_model_matches_keywords() -> None:
    payload = route_model("please debug this python code", capability="code")
    assert payload["ok"] is True
    assert payload["model"]


def test_capability_runtime_dispatches_search(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = AgentRuntime(data_dir=tmp_path)
    wrapped = CapabilityRuntime(inner=_Inner(), runtime=runtime, enabled=True)
    monkeypatch.setattr(
        "local_agent.capabilities.web_search",
        lambda query, limit=5: {"ok": True, "query": query, "results": []},
    )
    import asyncio
    import json

    text = asyncio.run(wrapped.call_tool("web_search", {"query": "atlas"}))
    assert json.loads(text)["query"] == "atlas"


class _Inner:
    def openai_tools(self):
        return []

    async def call_tool(self, name, arguments):
        return "{}"
