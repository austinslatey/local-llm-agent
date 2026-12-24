"""Multi-turn history, empty-final-reply fallback, and natural-language summaries."""

from __future__ import annotations

from typing import Any

import pytest

from local_agent.agent import Agent, looks_like_raw_json, sanitize_history
from local_agent.llm import LLMResponse, ToolCall
from local_agent.mock_llm import MockLLM


class ScriptedModel:
    def __init__(self, responses: list[LLMResponse], model: str = "scripted") -> None:
        self.model = model
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        self.calls.append({"messages": list(messages), "tools": tools})
        if not self.responses:
            return LLMResponse(content="done")
        return self.responses.pop(0)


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


def test_sanitize_history_keeps_user_and_assistant_turns() -> None:
    history = sanitize_history(
        [
            {"role": "system", "content": "ignore"},
            {"role": "user", "content": "List tasks"},
            {"role": "assistant", "content": "You have one open task."},
            {"role": "tool", "content": "{}"},
        ]
    )
    assert history == [
        {"role": "user", "content": "List tasks"},
        {"role": "assistant", "content": "You have one open task."},
    ]


def test_looks_like_raw_json() -> None:
    assert looks_like_raw_json('{"ok": true}') is True
    assert looks_like_raw_json("Here are your tasks.") is False


@pytest.mark.asyncio
async def test_history_is_included_in_follow_up_turns() -> None:
    model = ScriptedModel([LLMResponse(content="The vendor task is still open.")])
    result = await Agent(model, FakeRuntime(), system_prompt="test").run(
        "Is that task still open?",
        history=[
            {"role": "user", "content": "List the current open tasks."},
            {"role": "assistant", "content": "You have 1 open task: Renew vendor contract."},
        ],
    )
    assert result.status == "completed"
    roles = [message["role"] for message in model.calls[0]["messages"]]
    assert roles[:4] == ["system", "user", "assistant", "user"]
    assert "List the current open tasks." in model.calls[0]["messages"][1]["content"]
    assert result.output == "The vendor task is still open."


@pytest.mark.asyncio
async def test_empty_final_reply_after_tools_asks_for_natural_language() -> None:
    model = ScriptedModel(
        [
            LLMResponse(
                content="",
                tool_calls=[ToolCall(id="c1", name="list_tasks", arguments={})],
            ),
            LLMResponse(content=""),
            LLMResponse(content="You have one open task: **Renew vendor contract**."),
        ]
    )
    result = await Agent(model, FakeRuntime(), system_prompt="test").run("List the current open tasks.")
    assert result.status == "completed"
    assert "Renew vendor contract" in result.output
    assert result.output.strip()
    assert model.calls[-1]["tools"] is None
    assert any("plain, friendly natural language" in str(msg.get("content")) for msg in model.calls[-1]["messages"])


@pytest.mark.asyncio
async def test_json_only_final_reply_is_summarized() -> None:
    model = ScriptedModel(
        [
            LLMResponse(
                content="",
                tool_calls=[ToolCall(id="c1", name="list_tasks", arguments={})],
            ),
            LLMResponse(content='{"ok": true, "tasks": [{"id": "t1"}]}'),
            LLMResponse(content="You currently have one open task, t1."),
        ]
    )
    result = await Agent(model, FakeRuntime(), system_prompt="test").run("List tasks")
    assert result.output == "You currently have one open task, t1."
    assert not looks_like_raw_json(result.output)


@pytest.mark.asyncio
async def test_blank_summary_falls_back_to_readable_tool_results() -> None:
    model = ScriptedModel(
        [
            LLMResponse(
                content="",
                tool_calls=[ToolCall(id="c1", name="list_tasks", arguments={})],
            ),
            LLMResponse(content="   "),
            LLMResponse(content=""),
        ]
    )
    result = await Agent(model, FakeRuntime(), system_prompt="test").run("List tasks")
    assert result.status == "completed"
    assert result.output.strip()
    assert "Renew vendor contract" in result.output
    assert "{" not in result.output


class WorkspaceRuntime:
    def openai_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {"name": "list_tasks", "description": "list", "parameters": {}},
            },
            {
                "type": "function",
                "function": {"name": "triage_inbox", "description": "triage", "parameters": {}},
            },
            {
                "type": "function",
                "function": {"name": "email_status", "description": "email status", "parameters": {}},
            },
            {
                "type": "function",
                "function": {"name": "list_email", "description": "list email", "parameters": {}},
            },
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        if name == "list_tasks":
            return (
                '{"ok": true, "tasks": ['
                '{"id": "t1", "title": "Renew vendor contract", "status": "open", "priority": "high"}'
                "]}"
            )
        if name == "triage_inbox":
            return (
                '{"ok": true, "items": ['
                '{"title": "Vendor renewal", "preview": "Need a decision before Friday"}'
                "]}"
            )
        if name == "email_status":
            return (
                '{"ok": true, "configured": false, "connected": false, "source": "mailbox", '
                '"message": "Email is not configured."}'
            )
        if name == "list_email":
            return '{"ok": false, "configured": false, "source": "mailbox", "items": []}'
        return '{"ok": false, "message": "unknown tool"}'


@pytest.mark.asyncio
async def test_mock_email_follow_up_explains_missing_mailbox() -> None:
    agent = Agent(MockLLM(), WorkspaceRuntime(), system_prompt="test")
    first = await agent.run("List the high-priority open tasks.")
    follow = await agent.run(
        "Connect to my email and read anything important for me to do",
        history=[
            {"role": "user", "content": "List the high-priority open tasks."},
            {"role": "assistant", "content": first.output},
        ],
    )
    assert follow.status == "completed"
    assert "nothing further to add" not in follow.output.lower()
    assert "not configured" in follow.output.lower()
    assert "Vendor renewal" not in follow.output
    assert {event["name"] for event in follow.tool_events} == {"email_status"}


@pytest.mark.asyncio
async def test_mock_unknown_request_explains_available_tools() -> None:
    result = await Agent(MockLLM(), WorkspaceRuntime(), system_prompt="test").run(
        "Translate this paragraph into Latin."
    )
    assert result.status == "completed"
    assert "nothing further to add" not in result.output.lower()
    assert "workspace" in result.output.lower()
