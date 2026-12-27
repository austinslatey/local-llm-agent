"""Context-window estimates and automatic conversation compaction."""

from __future__ import annotations

from typing import Any

import pytest

from local_agent.agent import Agent
from local_agent.compaction import (
    compact_history,
    compact_messages,
    default_compact_at,
    estimate_breakdown,
    estimate_tokens,
    fallback_summary,
    resolve_context_window,
    should_compact,
)
from local_agent.llm import LLMResponse


class ScriptedModel:
    def __init__(self, responses: list[LLMResponse] | None = None, *, fail: bool = False) -> None:
        self.model = "scripted"
        self.responses = list(responses or [])
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        self.calls.append({"messages": list(messages), "tools": tools})
        if self.fail:
            raise RuntimeError("model unavailable")
        if self.responses:
            return self.responses.pop(0)
        return LLMResponse(content="Earlier we listed tasks and drafted a reply.")


class FakeRuntime:
    def openai_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {"name": "list_tasks", "description": "list", "parameters": {}},
            }
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        return '{"ok": true, "tasks": []}'


def test_estimate_tokens_uses_chars_over_four() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("a" * 40) == 10


def test_breakdown_includes_all_categories() -> None:
    breakdown = estimate_breakdown(
        system_prompt="You are a helpful assistant.",
        tools=[{"type": "function", "function": {"name": "list_tasks"}}],
        messages=[
            {"role": "user", "content": "List my open tasks."},
            {"role": "assistant", "content": "Checking now."},
            {"role": "tool", "content": '{"ok": true, "tasks": []}'},
        ],
        prompt="Thanks",
        context_window=8192,
        compact_at_tokens=7000,
    )
    assert breakdown["system_prompt"] > 0
    assert breakdown["tools"] > 0
    assert breakdown["conversation"] > 0
    assert breakdown["tool_results"] > 0
    assert breakdown["free"] < 8192
    assert breakdown["compact_at_tokens"] == 7000
    assert "about" in breakdown["label"]


def test_resolve_context_window_presets() -> None:
    assert resolve_context_window("auto") == 8192
    assert resolve_context_window(65536) == 65536
    assert default_compact_at(8192) == 6963


def test_compact_history_keeps_recent_turns_verbatim() -> None:
    history = []
    for index in range(8):
        history.append({"role": "user", "content": f"Question {index} " + ("detail " * 20)})
        history.append({"role": "assistant", "content": f"Answer {index} " + ("detail " * 20)})
    compacted, summary = compact_history(history, model=None, keep_recent=2)
    assert summary.startswith("[Earlier conversation summary]")
    assert compacted[-1]["content"].startswith("Answer 7")
    assert compacted[-2]["content"].startswith("Question 7")
    assert any(item["content"].startswith("[Earlier conversation summary]") for item in compacted)
    assert all("Question 0" not in item["content"] or item["content"].startswith("[Earlier") for item in compacted)


def test_fallback_compaction_when_model_fails() -> None:
    messages = [
        {"role": "user", "content": "Old question"},
        {"role": "assistant", "content": "Old answer"},
        {"role": "user", "content": "Recent question"},
        {"role": "assistant", "content": "Recent answer"},
        {"role": "user", "content": "Newest question"},
        {"role": "assistant", "content": "Newest answer"},
    ]
    compacted, summary = compact_messages(messages, model=ScriptedModel(fail=True), keep_recent=1)
    assert "Old question" in summary or "user:" in summary
    assert compacted[-1]["content"] == "Newest answer"
    assert fallback_summary(messages).startswith("[Earlier conversation summary]")


@pytest.mark.asyncio
async def test_agent_auto_compacts_when_over_threshold() -> None:
    history = []
    for index in range(6):
        history.append({"role": "user", "content": f"Turn {index} " + ("context " * 12)})
        history.append({"role": "assistant", "content": f"Reply {index} " + ("context " * 12)})
    model = ScriptedModel([LLMResponse(content="Compacted and answered.")])
    agent = Agent(
        model,
        FakeRuntime(),
        system_prompt="sys",
        context_window=2048,
        compact_at_tokens=280,
    )
    result = await agent.run("What should I do next?", history=history)
    assert result.status == "completed"
    assert result.compacted is True
    assert result.context_usage["window"] == 2048
    agent_call = next(
        call["messages"]
        for call in model.calls
        if any(item.get("content") == "What should I do next?" for item in call["messages"])
    )
    assert any(
        str(item.get("content") or "").startswith("[Earlier conversation summary]")
        for item in agent_call
    )
    assert any(str(item.get("content") or "").startswith("Reply 5") for item in agent_call)
    assert any(str(item.get("content") or "").startswith("Turn 0") for item in agent_call) is False


def test_should_compact_requires_enough_turns() -> None:
    breakdown = {"used": 9000, "compact_at_tokens": 1000}
    short = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
    ]
    assert should_compact(breakdown, short) is False
