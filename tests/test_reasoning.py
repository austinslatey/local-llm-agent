"""Reasoning extraction, mock thinking, and streamed run status."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from local_agent.agent import Agent
from local_agent.config import load_settings
from local_agent.llm import LLMResponse, extract_message_reasoning, split_reasoning
from local_agent.mock_llm import MockLLM
from local_agent.web.app import create_app


@pytest.fixture
def client(sample_workspace: Path, tmp_path: Path) -> TestClient:
    settings = load_settings(workspace=sample_workspace, runs_dir=tmp_path / "runs")
    with TestClient(create_app(settings)) as test_client:
        yield test_client


class RecordingTrace:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def record(self, event: dict[str, Any]) -> None:
        self.events.append(event)

    def close(self, final: dict[str, Any]) -> None:
        self.events.append({"type": "final", **final})


class FakeRuntime:
    def openai_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_tasks",
                    "description": "list",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        return '{"ok": true, "tasks": [{"id": "t1", "title": "Renew vendor contract", "status": "open"}]}'


def test_split_reasoning_strips_think_tags() -> None:
    content, reasoning = split_reasoning(
        "<think>Check the workspace first.</think>\nHere are the open tasks."
    )
    assert content == "Here are the open tasks."
    assert reasoning == "Check the workspace first."


def test_split_reasoning_keeps_provider_reasoning_and_tags() -> None:
    content, reasoning = split_reasoning(
        "<thinking>Then write the reply.</thinking>Done.",
        extra="Plan the tool calls.",
    )
    assert content == "Done."
    assert "Plan the tool calls." in reasoning
    assert "Then write the reply." in reasoning


def test_extract_message_reasoning_reads_common_fields() -> None:
    message = SimpleNamespace(reasoning_content="Look at inbox notes.", model_extra=None)
    assert extract_message_reasoning(message) == "Look at inbox notes."
    extra = SimpleNamespace(model_extra={"thinking": "Need list_tasks."})
    assert extract_message_reasoning(extra) == "Need list_tasks."
    dumped = {"reasoning": "Summarize the tool results."}
    assert extract_message_reasoning(dumped) == "Summarize the tool results."


def test_mock_llm_returns_scripted_thinking() -> None:
    model = MockLLM()
    first = model.complete(
        [{"role": "user", "content": "List the current open tasks."}],
        tools=[{"type": "function", "function": {"name": "list_tasks"}}],
    )
    assert first.tool_calls
    assert "list_tasks" in first.reasoning
    assert "inspect the workspace" in first.reasoning

    second = model.complete(
        [
            {"role": "user", "content": "List the current open tasks."},
            {
                "role": "tool",
                "name": "list_tasks",
                "content": '{"ok": true, "tasks": [{"id": "t1", "title": "Renew vendor contract"}]}',
            },
        ]
    )
    assert not second.tool_calls
    assert second.content
    assert "tools have finished" in second.reasoning.lower()


@pytest.mark.asyncio
async def test_agent_records_thinking_and_waiting_status() -> None:
    tracer = RecordingTrace()
    result = await Agent(MockLLM(), FakeRuntime(), system_prompt="test", tracer=tracer).run(
        "List the current open tasks."
    )
    assert result.status == "completed"
    assert result.output.strip()
    types = [event["type"] for event in tracer.events]
    assert "thinking" in types
    assert "status" in types
    phases = [event.get("phase") for event in tracer.events if event.get("type") == "status"]
    assert "waiting_model" in phases
    assert "tool_call" in phases
    assert "tool_result" in phases
    thinking = [event["content"] for event in tracer.events if event.get("type") == "thinking"]
    assert thinking
    assert any("list_tasks" in text for text in thinking)


@pytest.mark.asyncio
async def test_agent_strips_think_tags_from_final_reply() -> None:
    class TaggedModel:
        model = "tagged"

        def complete(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
        ) -> LLMResponse:
            return LLMResponse(
                content="<think>No tools needed.</think>\nI can list tasks or search notes.",
            )

    tracer = RecordingTrace()
    result = await Agent(TaggedModel(), FakeRuntime(), system_prompt="test", tracer=tracer).run(
        "What can you do?"
    )
    assert result.output == "I can list tasks or search notes."
    assert "<think>" not in result.output
    thinking = [event["content"] for event in tracer.events if event.get("type") == "thinking"]
    assert thinking == ["No tools needed."]


def _read_sse(response) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in response.iter_lines():
        text = line.decode("utf-8") if isinstance(line, bytes) else str(line)
        if text.startswith("data: "):
            events.append(json.loads(text[6:]))
    return events


def test_stream_emits_thinking_status_and_final_reply(client: TestClient) -> None:
    with client.stream(
        "POST",
        "/api/run/stream",
        json={"prompt": "List the current open tasks.", "mock": True},
    ) as response:
        assert response.status_code == 200
        events = _read_sse(response)

    types = [event.get("type") for event in events]
    assert "status" in types
    assert "thinking" in types
    assert "tool" in types
    assert "run_complete" in types
    thinking = [event.get("content") or "" for event in events if event.get("type") == "thinking"]
    assert any("list_tasks" in text for text in thinking)
    complete = next(event for event in events if event.get("type") == "run_complete")
    assert complete["result"]["status"] == "completed"
    assert complete["result"]["output"].strip()
    assert any(event.get("name") == "list_tasks" for event in events if event.get("type") == "tool")


def test_studio_assets_include_thinking_panel(client: TestClient) -> None:
    html = client.get("/").text
    script = client.get("/static/app.js").text
    styles = client.get("/static/styles.css").text
    assert "thinking" in html.lower()
    assert "appendThinkingCard" in script
    assert "thinking-card" in styles
    assert 'event.type === "thinking"' in script
    assert 'event.type === "status"' in script
    assert "Copy prompt" in script
    assert "Copy thinking" in script
    assert "Copy output" in script
    assert "copy-chat" in styles
