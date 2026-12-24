"""Agent loop tests for native calls, fallback parsing, limits, and recovery."""

from __future__ import annotations

from typing import Any

import pytest

from local_agent.agent import Agent
from local_agent.llm import LLMResponse, ToolCall


class ScriptedModel:
    def __init__(self, responses: list[LLMResponse], model: str = "scripted") -> None:
        self.model = model
        self.responses = list(responses)
        self.calls = 0

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        self.calls += 1
        if not self.responses:
            return LLMResponse(content="done")
        return self.responses.pop(0)


class FakeRuntime:
    def __init__(self, results: dict[str, str] | None = None, fail: bool = False) -> None:
        self.results = results or {}
        self.fail = fail
        self.invocations: list[tuple[str, dict[str, Any]]] = []

    def openai_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "read",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write_note",
                    "description": "write",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        self.invocations.append((name, arguments))
        if self.fail:
            raise RuntimeError("disk exploded")
        return self.results.get(name, '{"ok": true}')


@pytest.mark.asyncio
async def test_native_tool_calling_loop() -> None:
    model = ScriptedModel(
        [
            LLMResponse(
                content="",
                tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "notes/a.md"})],
            ),
            LLMResponse(content="The note says hello."),
        ]
    )
    runtime = FakeRuntime({"read_file": '{"ok": true, "content": "hello"}'})
    result = await Agent(model, runtime, system_prompt="test").run("Read the note")
    assert result.status == "completed"
    assert result.output == "The note says hello."
    assert runtime.invocations[0][0] == "read_file"
    assert result.used_fallback_parser is False


@pytest.mark.asyncio
async def test_fallback_json_tool_calling() -> None:
    model = ScriptedModel(
        [
            LLMResponse(content='{"name": "read_file", "arguments": {"path": "README.md"}}'),
            LLMResponse(content="README loaded."),
        ]
    )
    runtime = FakeRuntime({"read_file": '{"ok": true}'})
    result = await Agent(model, runtime, system_prompt="test").run("Read README")
    assert result.used_fallback_parser is True
    assert runtime.invocations[0][0] == "read_file"
    assert result.output == "README loaded."


@pytest.mark.asyncio
async def test_max_step_guardrail() -> None:
    looping = LLMResponse(
        content="",
        tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "a.md"})],
    )
    model = ScriptedModel([looping, looping, looping])
    runtime = FakeRuntime()
    result = await Agent(model, runtime, system_prompt="test", max_steps=2).run("loop")
    assert result.status == "max_steps"
    assert result.steps == 2
    assert "Stopped after 2 steps" in result.output


@pytest.mark.asyncio
async def test_tool_error_recovery_feeds_structured_error() -> None:
    model = ScriptedModel(
        [
            LLMResponse(
                content="",
                tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "missing.md"})],
            ),
            LLMResponse(content="The file was missing, so I stopped."),
        ]
    )
    runtime = FakeRuntime(fail=True)
    result = await Agent(model, runtime, system_prompt="test").run("Read missing")
    assert result.status == "completed"
    tool_message = next(msg for msg in result.messages if msg.get("role") == "tool")
    assert "disk exploded" in tool_message["content"]
    assert "RuntimeError" in tool_message["content"]


@pytest.mark.asyncio
async def test_dry_run_skips_mutating_tools() -> None:
    model = ScriptedModel(
        [
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="write_note",
                        arguments={"path": "notes/x.md", "content": "hi"},
                    )
                ],
            ),
            LLMResponse(content="Dry-run complete."),
        ]
    )
    runtime = FakeRuntime()
    result = await Agent(model, runtime, system_prompt="test", dry_run=True).run("Write a note")
    assert runtime.invocations == []
    assert "dry_run" in result.tool_events[0]["result"]
