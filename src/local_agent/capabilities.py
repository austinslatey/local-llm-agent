"""Optional agent tools kept out of the default MCP context."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from local_agent.runtime import AgentRuntime, capabilities_enabled
from local_agent.tools.browser import browse_page
from local_agent.tools.image import generate_image
from local_agent.tools.routing import route_model
from local_agent.tools.search import web_search
from local_agent.tools.speech import speak_text
from local_agent.tools.vision import describe_image

CAPABILITY_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "memory_search",
            "description": "Search durable agent memory. Optional capability tool.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "schedule_job",
            "description": "Create a scheduled job from a plain-language request.",
            "parameters": {
                "type": "object",
                "properties": {"request": {"type": "string"}},
                "required": ["request"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "spawn_subagent",
            "description": "Spawn an isolated subagent and return its id.",
            "parameters": {
                "type": "object",
                "properties": {"task": {"type": "string"}},
                "required": ["task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sandbox",
            "description": "Run a command in the local or Docker sandbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "array", "items": {"type": "string"}},
                    "backend": {"type": "string"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web. Prefers local SearXNG, then a hosted API, then DuckDuckGo.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browse_page",
            "description": "Open a public http(s) page with Playwright when installed, otherwise fetch text.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "describe_image",
            "description": "Describe a local image with a vision-capable model.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "prompt": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "speak_text",
            "description": "Synthesize speech with the existing local TTS engines.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}, "voice": {"type": "string"}},
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_image",
            "description": "Generate an image with the existing local ComfyUI install.",
            "parameters": {
                "type": "object",
                "properties": {"prompt": {"type": "string"}},
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "route_model",
            "description": "Choose a model for a task or capability using routing rules.",
            "parameters": {
                "type": "object",
                "properties": {"task": {"type": "string"}, "capability": {"type": "string"}},
                "required": ["task"],
            },
        },
    },
]


class CapabilityRuntime:
    """Wrap an MCP runtime and optionally expose extra tools."""

    def __init__(self, inner: Any, runtime: AgentRuntime, *, enabled: bool | None = None) -> None:
        self.inner = inner
        self.runtime = runtime
        self.enabled = capabilities_enabled() if enabled is None else enabled

    def openai_tools(self) -> list[dict[str, Any]]:
        tools = list(self.inner.openai_tools())
        if self.enabled:
            tools.extend(CAPABILITY_TOOLS)
        return tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        if self.enabled and name in {item["function"]["name"] for item in CAPABILITY_TOOLS}:
            return self._call_capability(name, arguments or {})
        return await self.inner.call_tool(name, arguments)

    def _call_capability(self, name: str, arguments: dict[str, Any]) -> str:
        try:
            payload = self._dispatch(name, arguments)
            return json.dumps(payload, ensure_ascii=False)
        except Exception as exc:  # noqa: BLE001 - return structured tool errors
            return json.dumps({"ok": False, "error": type(exc).__name__, "message": str(exc)}, ensure_ascii=False)

    def _dispatch(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "memory_search":
            hits = [item.to_dict() for item in self.runtime.memory.search(str(arguments.get("query") or ""))]
            return {"ok": True, "items": hits}
        if name == "schedule_job":
            job = self.runtime.scheduler.add_from_text(str(arguments.get("request") or ""))
            return {"ok": True, "job": job.to_dict()}
        if name == "spawn_subagent":
            record = self.runtime.subagents.spawn(str(arguments.get("task") or ""))
            return {"ok": True, "subagent": record.to_dict()}
        if name == "run_sandbox":
            command = arguments.get("command") or []
            if not isinstance(command, list):
                raise ValueError("command must be a list of strings")
            result = self.runtime.sandbox.run(
                [str(part) for part in command],
                backend=str(arguments.get("backend") or "local"),
            )
            return result.to_dict()
        if name == "web_search":
            return web_search(str(arguments.get("query") or ""), limit=int(arguments.get("limit") or 5))
        if name == "browse_page":
            return browse_page(str(arguments.get("url") or ""))
        if name == "describe_image":
            return describe_image(
                str(arguments.get("path") or ""),
                prompt=str(arguments.get("prompt") or "Describe this image in a few sentences."),
                settings=self.runtime.settings,
            )
        if name == "speak_text":
            output = Path(self.runtime.data_dir) / "tools" / "speech.wav"
            return speak_text(str(arguments.get("text") or ""), output, voice=str(arguments.get("voice") or "auto"))
        if name == "generate_image":
            output_dir = Path(self.runtime.settings.images_dir)
            return generate_image(str(arguments.get("prompt") or ""), output_dir)
        if name == "route_model":
            return route_model(
                str(arguments.get("task") or ""),
                capability=str(arguments.get("capability") or "chat"),
                settings=self.runtime.settings,
            )
        return {"ok": False, "error": "UnknownTool", "message": name}
