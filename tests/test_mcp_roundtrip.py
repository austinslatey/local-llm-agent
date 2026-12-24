"""MCP server tools and stdio client-server round-trip."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from mcp import Client

from local_agent.config import load_settings
from local_agent.mcp_client import MCPClientManager
from local_agent.mcp_server.server import mcp


@pytest.mark.asyncio
async def test_in_memory_mcp_tools(sample_workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_AGENT_WORKSPACE", str(sample_workspace))
    async with Client(mcp) as client:
        listing = await client.list_tools()
        names = {tool.name for tool in listing.tools}
        assert {
            "list_files",
            "search_notes",
            "read_file",
            "write_note",
            "list_tasks",
            "add_task",
            "complete_task",
            "triage_inbox",
            "fetch_url",
            "email_status",
            "list_email",
            "search_email",
            "read_email",
        } <= names
        result = await client.call_tool("read_file", {"path": "notes/project-atlas.md"})
        payload = json.loads(result.content[0].text)
        assert payload["ok"] is True
        escaped = await client.call_tool("read_file", {"path": "../outside.md"})
        denied = json.loads(escaped.content[0].text)
        assert denied["ok"] is False
        status = json.loads((await client.call_tool("email_status", {})).content[0].text)
        assert status["configured"] is False
        listed = json.loads((await client.call_tool("list_email", {"limit": 5})).content[0].text)
        assert listed["ok"] is False
        assert listed["configured"] is False
        assert listed.get("items") == []


@pytest.mark.asyncio
async def test_stdio_client_server_roundtrip(sample_workspace: Path) -> None:
    settings = load_settings(workspace=sample_workspace)
    async with MCPClientManager(settings) as manager:
        names = {tool.name for tool in manager.list_tools()}
        assert "triage_inbox" in names
        assert "list_email" in names
        text = await manager.call_tool("list_tasks", {"status": "open"})
        payload = json.loads(text)
        assert payload["ok"] is True
        assert payload["count"] >= 1
        blocked = await manager.call_tool("read_file", {"path": "/etc/passwd"})
        denied = json.loads(blocked)
        assert denied["ok"] is False
        openai_tools = manager.openai_tools()
        assert openai_tools[0]["type"] == "function"
        assert "parameters" in openai_tools[0]["function"]
