"""Inspectable tool-calling agent loop for local OpenAI-compatible models."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from local_agent.llm import ChatModel, ToolCall
from local_agent.prompts import load_system_prompt
from local_agent.tool_parse import normalize_tool_calls

MUTATING_TOOLS = frozenset({"write_note", "add_task", "complete_task"})

ConfirmFn = Callable[[ToolCall], bool]
ProgressFn = Callable[[str], None]


class ToolRuntime(Protocol):
    def openai_tools(self) -> list[dict[str, Any]]: ...

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str: ...


class TraceSink(Protocol):
    def record(self, event: dict[str, Any]) -> None: ...

    def close(self, final: dict[str, Any]) -> None: ...


class NullTrace:
    def record(self, event: dict[str, Any]) -> None:
        return None

    def close(self, final: dict[str, Any]) -> None:
        return None


@dataclass
class AgentResult:
    status: str
    output: str
    steps: int
    messages: list[dict[str, Any]] = field(default_factory=list)
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    used_fallback_parser: bool = False
    latency_ms: float = 0.0
    usage: dict[str, int] = field(default_factory=dict)
    trace_path: str | None = None


def _accumulate_usage(total: dict[str, int], usage: dict[str, int] | None) -> None:
    if not usage:
        return
    for key, value in usage.items():
        total[key] = total.get(key, 0) + int(value)


def _assistant_message(content: str, tool_calls: list[ToolCall]) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content or None}
    if tool_calls:
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(call.arguments, ensure_ascii=False),
                },
            }
            for call in tool_calls
        ]
    return message


class Agent:
    def __init__(
        self,
        model: ChatModel,
        runtime: ToolRuntime,
        *,
        prompt_version: str = "v1",
        system_prompt: str | None = None,
        max_steps: int = 12,
        dry_run: bool = False,
        confirm: ConfirmFn | None = None,
        progress: ProgressFn | None = None,
        tracer: TraceSink | None = None,
    ) -> None:
        self.model = model
        self.runtime = runtime
        self.prompt_version = prompt_version
        self.system_prompt = system_prompt or load_system_prompt(prompt_version)
        self.max_steps = max_steps
        self.dry_run = dry_run
        self.confirm = confirm
        self.progress = progress or (lambda _msg: None)
        self.tracer = tracer or NullTrace()

    async def run(
        self,
        task: str,
        *,
        history: list[dict[str, Any]] | None = None,
    ) -> AgentResult:
        started = time.perf_counter()
        messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": task})

        tools = self.runtime.openai_tools()
        tool_events: list[dict[str, Any]] = []
        usage_total: dict[str, int] = {}
        used_fallback = False
        status = "completed"
        output = ""
        steps = 0

        self.tracer.record(
            {
                "type": "start",
                "model": getattr(self.model, "model", "unknown"),
                "prompt_version": self.prompt_version,
                "task": task,
                "dry_run": self.dry_run,
                "tools": [item.get("function", {}).get("name") for item in tools],
            }
        )

        try:
            for step in range(1, self.max_steps + 1):
                steps = step
                self.progress(f"Step {step}/{self.max_steps}: calling {self.model.model}")
                response = self.model.complete(messages, tools=tools or None)
                _accumulate_usage(usage_total, response.usage)
                tool_calls, fallback = normalize_tool_calls(response.tool_calls, response.content)
                used_fallback = used_fallback or fallback

                self.tracer.record(
                    {
                        "type": "llm",
                        "step": step,
                        "content": response.content,
                        "tool_calls": [
                            {"id": c.id, "name": c.name, "arguments": c.arguments} for c in tool_calls
                        ],
                        "fallback_parser": fallback,
                        "latency_ms": round(response.latency_ms, 2),
                        "usage": response.usage,
                        "finish_reason": response.finish_reason,
                    }
                )

                if not tool_calls:
                    output = (response.content or "").strip()
                    messages.append({"role": "assistant", "content": output})
                    self.progress("Final answer ready")
                    break

                messages.append(_assistant_message(response.content, tool_calls))
                for call in tool_calls:
                    result_text = await self._execute_tool(call)
                    event = {
                        "step": step,
                        "id": call.id,
                        "name": call.name,
                        "arguments": call.arguments,
                        "result": result_text,
                    }
                    tool_events.append(event)
                    self.tracer.record({"type": "tool", **event})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "name": call.name,
                            "content": result_text,
                        }
                    )
            else:
                status = "max_steps"
                output = (
                    f"Stopped after {self.max_steps} steps without a final answer. "
                    "Inspect the trace and retry with a narrower task or a higher --max-steps."
                )
                messages.append({"role": "assistant", "content": output})
                self.progress(output)
        except Exception as exc:  # noqa: BLE001 - convert unexpected failures into a result
            status = "error"
            output = f"Agent run failed: {exc}"
            self.tracer.record({"type": "error", "error": str(exc)})
            self.progress(output)

        latency_ms = (time.perf_counter() - started) * 1000
        result = AgentResult(
            status=status,
            output=output,
            steps=steps,
            messages=messages,
            tool_events=tool_events,
            used_fallback_parser=used_fallback,
            latency_ms=latency_ms,
            usage=usage_total,
        )
        self.tracer.close(
            {
                "status": status,
                "output": output,
                "steps": steps,
                "latency_ms": round(latency_ms, 2),
                "usage": usage_total,
                "used_fallback_parser": used_fallback,
            }
        )
        trace_path = getattr(self.tracer, "path", None)
        if trace_path is not None:
            result.trace_path = str(trace_path)
        return result

    async def _execute_tool(self, call: ToolCall) -> str:
        mutating = call.name in MUTATING_TOOLS
        if self.dry_run and mutating:
            payload = {
                "ok": True,
                "dry_run": True,
                "skipped": call.name,
                "arguments": call.arguments,
                "message": f"Dry-run: skipped mutating tool {call.name}.",
            }
            self.progress(f"Dry-run skipped {call.name}")
            return json.dumps(payload, ensure_ascii=False)

        if mutating and self.confirm is not None and not self.confirm(call):
            payload = {
                "ok": False,
                "error": "user_rejected",
                "message": f"User declined mutating tool {call.name}.",
            }
            self.progress(f"User declined {call.name}")
            return json.dumps(payload, ensure_ascii=False)

        self.progress(f"Tool {call.name}({json.dumps(call.arguments, ensure_ascii=False)})")
        try:
            result = await self.runtime.call_tool(call.name, call.arguments)
        except Exception as exc:  # noqa: BLE001 - feed structured errors back to the model
            result = json.dumps(
                {
                    "ok": False,
                    "error": type(exc).__name__,
                    "message": str(exc),
                    "tool": call.name,
                },
                ensure_ascii=False,
            )
        preview = result if len(result) < 240 else result[:237] + "..."
        self.progress(f"Result: {preview}")
        return result
