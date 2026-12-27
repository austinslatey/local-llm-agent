"""MCP client manager: discover tools and execute calls over stdio."""

from __future__ import annotations

import json
import os
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters

from local_agent.config import Settings, is_frozen, repo_root


@dataclass(slots=True)
class DiscoveredTool:
    name: str
    server: str
    original_name: str
    description: str
    input_schema: dict[str, Any]


@dataclass
class MCPClientManager:
    """Connect to the built-in workspace server and any extra stdio MCP servers."""

    settings: Settings
    include_builtin: bool = True
    extra_config: Path | None = None
    _stack: AsyncExitStack | None = field(default=None, init=False, repr=False)
    _clients: dict[str, Client] = field(default_factory=dict, init=False, repr=False)
    _tools: dict[str, DiscoveredTool] = field(default_factory=dict, init=False, repr=False)

    async def __aenter__(self) -> MCPClientManager:
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def start(self) -> None:
        if self._stack is not None:
            return
        self._stack = AsyncExitStack()
        await self._stack.__aenter__()
        try:
            if self.include_builtin:
                await self._connect("workspace", self._builtin_params())
            for name, params in self._extra_servers():
                if name in self._clients:
                    continue
                await self._connect(name, params)
            await self._discover()
        except Exception:
            await self.close()
            raise

    async def close(self) -> None:
        stack = self._stack
        self._stack = None
        self._clients.clear()
        self._tools.clear()
        if stack is not None:
            await stack.__aexit__(None, None, None)

    def openai_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        for tool in self._tools.values():
            schema = tool.input_schema or {"type": "object", "properties": {}}
            if schema.get("type") != "object":
                schema = {"type": "object", "properties": {}, "additionalProperties": True}
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": schema,
                    },
                }
            )
        return tools

    def list_tools(self) -> list[DiscoveredTool]:
        return list(self._tools.values())

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        tool = self._tools.get(name)
        if tool is None:
            return json.dumps(
                {
                    "ok": False,
                    "error": "UnknownTool",
                    "message": f"Unknown tool {name!r}. Available: {sorted(self._tools)}",
                },
                ensure_ascii=False,
            )
        client = self._clients[tool.server]
        try:
            result = await client.call_tool(tool.original_name, arguments or {})
        except Exception as exc:  # noqa: BLE001 - return structured errors to the agent
            return json.dumps(
                {
                    "ok": False,
                    "error": type(exc).__name__,
                    "message": str(exc),
                    "tool": name,
                },
                ensure_ascii=False,
            )
        return _result_to_text(result)

    def _builtin_params(self) -> StdioServerParameters:
        env = _child_env()
        env["LOCAL_AGENT_WORKSPACE"] = str(self.settings.workspace)
        if getattr(self.settings, "live_mailbox", False):
            env["LOCAL_AGENT_LIVE_MAILBOX"] = "1"
        if is_frozen():
            return StdioServerParameters(
                command=sys.executable,
                args=["--mcp-server"],
                env=env,
                cwd=str(self.settings.workspace),
            )
        src = str(repo_root() / "src")
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = src if not existing else src + os.pathsep + existing
        return StdioServerParameters(
            command=sys.executable,
            args=["-m", "local_agent.mcp_server"],
            env=env,
            cwd=str(repo_root()),
        )

    def _extra_servers(self) -> list[tuple[str, StdioServerParameters]]:
        config_path = self.extra_config or self.settings.mcp_config
        if not config_path.is_file():
            return []
        try:
            payload = json.loads(config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid MCP config {config_path}: {exc}") from exc
        servers = payload.get("mcpServers") or payload.get("servers") or {}
        if not isinstance(servers, dict):
            raise ValueError(f"MCP config {config_path} must contain an mcpServers object.")
        discovered: list[tuple[str, StdioServerParameters]] = []
        for name, spec in servers.items():
            if not isinstance(spec, dict):
                continue
            command = spec.get("command")
            if not command:
                continue
            # The built-in workspace server is launched separately.
            args = [str(item) for item in (spec.get("args") or [])]
            if name == "workspace" and _is_builtin_workspace(command, args):
                continue
            env = _child_env()
            extra_env = spec.get("env") or {}
            if isinstance(extra_env, dict):
                env.update({str(key): str(value) for key, value in extra_env.items()})
            cwd = spec.get("cwd")
            discovered.append(
                (
                    str(name),
                    StdioServerParameters(
                        command=str(command),
                        args=args,
                        env=env,
                        cwd=str(cwd) if cwd else str(repo_root()),
                    ),
                )
            )
        return discovered

    async def _connect(self, name: str, params: StdioServerParameters) -> None:
        assert self._stack is not None
        client = Client(params)
        await self._stack.enter_async_context(client)
        self._clients[name] = client

    async def _discover(self) -> None:
        claimed: dict[str, str] = {}
        pending: list[DiscoveredTool] = []
        for server_name, client in self._clients.items():
            listing = await client.list_tools()
            for tool in listing.tools:
                original = tool.name
                public = original
                if public in claimed and claimed[public] != server_name:
                    public = f"{server_name}__{original}"
                claimed[public] = server_name
                pending.append(
                    DiscoveredTool(
                        name=public,
                        server=server_name,
                        original_name=original,
                        description=tool.description or f"MCP tool {original} from {server_name}",
                        input_schema=dict(tool.input_schema or {}),
                    )
                )
        self._tools = {tool.name: tool for tool in pending}


def _is_builtin_workspace(command: str, args: list[str]) -> bool:
    joined = " ".join([command, *args]).replace("\\", "/")
    return "local_agent.mcp_server" in joined or "local_agent/mcp_server" in joined


def _child_env() -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if value is not None}
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return env


def _result_to_text(result: Any) -> str:
    chunks: list[str] = []
    for block in getattr(result, "content", None) or []:
        text = getattr(block, "text", None)
        if text:
            chunks.append(text)
        else:
            chunks.append(str(block))
    if chunks:
        body = "\n".join(chunks)
    elif getattr(result, "structured_content", None) is not None:
        body = json.dumps(result.structured_content, ensure_ascii=False)
    else:
        body = ""
    if getattr(result, "is_error", False):
        return json.dumps(
            {"ok": False, "error": "MCPToolError", "message": body or "Tool returned an error."},
            ensure_ascii=False,
        )
    return body
