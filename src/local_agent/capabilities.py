"""Optional agent tools kept out of the default MCP context."""

from __future__ import annotations

import json
from typing import Any

from local_agent.runtime import AgentRuntime, capabilities_enabled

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
]


class CapabilityRuntime:
    """Wrap an MCP runtime and optionally expose memory/schedule/subagent/sandbox tools."""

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
            if name == "memory_search":
                hits = [item.to_dict() for item in self.runtime.memory.search(str(arguments.get("query") or ""))]
                return json.dumps({"ok": True, "items": hits}, ensure_ascii=False)
            if name == "schedule_job":
                job = self.runtime.scheduler.add_from_text(str(arguments.get("request") or ""))
                return json.dumps({"ok": True, "job": job.to_dict()}, ensure_ascii=False)
            if name == "spawn_subagent":
                record = self.runtime.subagents.spawn(str(arguments.get("task") or ""))
                return json.dumps({"ok": True, "subagent": record.to_dict()}, ensure_ascii=False)
            if name == "run_sandbox":
                command = arguments.get("command") or []
                if not isinstance(command, list):
                    raise ValueError("command must be a list of strings")
                result = self.runtime.sandbox.run(
                    [str(part) for part in command],
                    backend=str(arguments.get("backend") or "local"),
                )
                return json.dumps(result.to_dict(), ensure_ascii=False)
        except Exception as exc:  # noqa: BLE001 - return structured tool errors
            return json.dumps({"ok": False, "error": type(exc).__name__, "message": str(exc)}, ensure_ascii=False)
        return json.dumps({"ok": False, "error": "UnknownTool", "message": name}, ensure_ascii=False)
