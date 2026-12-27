"""Inspectable tool-calling agent loop for local OpenAI-compatible models."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from local_agent.compaction import (
    compact_messages,
    default_compact_at,
    estimate_breakdown,
    resolve_context_window,
    should_compact,
)
from local_agent.llm import ChatModel, LLMResponse, ToolCall, split_reasoning
from local_agent.prompts import load_system_prompt
from local_agent.tool_parse import normalize_tool_calls

MUTATING_TOOLS = frozenset({"write_note", "add_task", "complete_task"})
SUMMARY_PROMPT = (
    "The tools have finished. Answer the user in plain, friendly natural language "
    "based on the tool results. Use Markdown bullets or short paragraphs if they help. "
    "Do not dump raw JSON. Do not call tools."
)
EMPTY_REPLY_FALLBACK = (
    "I finished that request, but I do not have a written answer yet. "
    "Ask a follow-up or rephrase the question and I will try again."
)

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
    context_usage: dict[str, Any] = field(default_factory=dict)
    compacted: bool = False


def _accumulate_usage(total: dict[str, int], usage: dict[str, int] | None) -> None:
    if not usage:
        return
    for key, value in usage.items():
        total[key] = total.get(key, 0) + int(value)


def sanitize_history(history: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    """Keep prior user/assistant chat turns and drop tool payloads."""
    cleaned: list[dict[str, str]] = []
    for item in history or []:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "")
        content = item.get("content")
        if role not in {"user", "assistant"}:
            continue
        if content is None:
            continue
        text = str(content).strip()
        if not text or text == SUMMARY_PROMPT:
            continue
        cleaned.append({"role": role, "content": text})
    return cleaned


def chat_history_from_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Return user-visible chat turns from a full agent transcript."""
    return sanitize_history(messages)


def looks_like_raw_json(text: str) -> bool:
    """Return True when the whole reply is a JSON object or array."""
    candidate = (text or "").strip()
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        candidate = "\n".join(lines).strip()
    if not candidate or candidate[0] not in "{[":
        return False
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return False
    return isinstance(parsed, (dict, list))


def needs_natural_language_reply(text: str) -> bool:
    stripped = (text or "").strip()
    return (not stripped) or looks_like_raw_json(stripped)


def synthesize_tool_summary(tool_events: list[dict[str, Any]]) -> str:
    """Build a readable fallback when the model never produces a chat reply."""
    if not tool_events:
        return EMPTY_REPLY_FALLBACK
    lines = ["Here's what I found:", ""]
    for event in tool_events:
        name = str(event.get("name") or "tool")
        raw = event.get("result") or ""
        parsed: Any
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            parsed = raw
        lines.append(f"**{name}**")
        lines.extend(_summarize_tool_payload(parsed))
        lines.append("")
    summary = "\n".join(lines).strip()
    return summary or EMPTY_REPLY_FALLBACK


def _summarize_tool_payload(parsed: Any) -> list[str]:
    if isinstance(parsed, dict):
        if parsed.get("ok") is False:
            message = parsed.get("message") or parsed.get("error") or "The tool returned an error."
            return [f"- {message}"]
        if isinstance(parsed.get("tasks"), list):
            rows = parsed["tasks"]
            if not rows:
                return ["- No matching tasks."]
            items = []
            for task in rows:
                if isinstance(task, dict):
                    items.append(
                        f"- {task.get('id', '?')}: {task.get('title', 'Untitled')} "
                        f"({task.get('status', 'open')})"
                    )
            return items or ["- Task list returned."]
        if isinstance(parsed.get("files"), list):
            files = parsed["files"]
            if not files:
                return ["- No files matched."]
            items = []
            for row in files[:20]:
                if isinstance(row, dict):
                    items.append(f"- {row.get('path') or row.get('name') or row}")
                else:
                    items.append(f"- {row}")
            return items
        if isinstance(parsed.get("items"), list):
            items = parsed["items"]
            if not items:
                return ["- Nothing to show."]
            lines = []
            for row in items[:12]:
                if isinstance(row, dict):
                    title = row.get("title") or row.get("path") or row.get("name") or "item"
                    preview = str(row.get("preview") or row.get("snippet") or "").strip()
                    lines.append(f"- {title}" + (f" — {preview[:80]}" if preview else ""))
                else:
                    lines.append(f"- {row}")
            return lines
        if parsed.get("path") and parsed.get("content") is not None:
            excerpt = str(parsed.get("content") or "").strip()
            if not excerpt:
                return [f"- `{parsed['path']}` is empty."]
            clipped = excerpt if len(excerpt) < 400 else excerpt[:397] + "..."
            return [f"- Read `{parsed['path']}`:", "", clipped]
        if parsed.get("task") and isinstance(parsed.get("task"), dict):
            task = parsed["task"]
            return [f"- {task.get('id', 'task')}: {task.get('title', 'updated')} ({task.get('status', '')})"]
        message = parsed.get("message") or parsed.get("summary")
        if message:
            return [f"- {message}"]
        keys = ", ".join(str(key) for key in list(parsed)[:8])
        return [f"- Returned fields: {keys}."]
    if isinstance(parsed, list):
        if not parsed:
            return ["- Empty list."]
        return [f"- {item}" for item in parsed[:12]]
    text = str(parsed).strip()
    if not text:
        return ["- Done."]
    clipped = text if len(text) < 400 else text[:397] + "..."
    return [clipped]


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
        context_window: int | None = None,
        compact_at_tokens: int | None = None,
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
        self.context_window = resolve_context_window(context_window)
        self.compact_at_tokens = int(compact_at_tokens or default_compact_at(self.context_window))

    def _status(self, phase: str, message: str, *, step: int | str | None = None) -> None:
        event: dict[str, Any] = {"type": "status", "phase": phase, "message": message}
        if step is not None:
            event["step"] = step
        self.tracer.record(event)
        self.progress(message)

    def _record_thinking(self, reasoning: str, *, step: int | str) -> None:
        text = (reasoning or "").strip()
        if not text:
            return
        self.tracer.record({"type": "thinking", "step": step, "content": text})
        preview = text if len(text) < 240 else text[:237] + "..."
        self.progress(f"Thinking: {preview}")

    def _complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        step: int | str,
        waiting_message: str,
    ) -> LLMResponse:
        self._status("waiting_model", waiting_message, step=step)
        response = self.model.complete(messages, tools=tools)
        content, reasoning = split_reasoning(response.content, response.reasoning)
        response.content = content
        response.reasoning = reasoning
        self._record_thinking(reasoning, step=step)
        return response

    async def run(
        self,
        task: str,
        *,
        history: list[dict[str, Any]] | None = None,
    ) -> AgentResult:
        started = time.perf_counter()
        messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        messages.extend(sanitize_history(history))
        messages.append({"role": "user", "content": task})

        tools = self.runtime.openai_tools()
        tool_events: list[dict[str, Any]] = []
        usage_total: dict[str, int] = {}
        used_fallback = False
        status = "completed"
        output = ""
        steps = 0
        compacted = False
        messages, compacted = self._maybe_compact(messages, tools, compacted=compacted)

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
                messages, compacted = self._maybe_compact(messages, tools, compacted=compacted)
                response = self._complete(
                    messages,
                    tools or None,
                    step=step,
                    waiting_message=f"Step {step}/{self.max_steps}: waiting on {self.model.model}",
                )
                _accumulate_usage(usage_total, response.usage)
                tool_calls, fallback = normalize_tool_calls(response.tool_calls, response.content)
                used_fallback = used_fallback or fallback

                self.tracer.record(
                    {
                        "type": "llm",
                        "step": step,
                        "content": response.content,
                        "reasoning": response.reasoning,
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
                    if tool_events and needs_natural_language_reply(output):
                        output = self._natural_language_reply(messages, tool_events, usage_total)
                    elif not output:
                        output = EMPTY_REPLY_FALLBACK
                    messages.append({"role": "assistant", "content": output})
                    self._status("final_answer", "Final answer ready", step=step)
                    break

                messages.append(_assistant_message(response.content, tool_calls))
                names = ", ".join(call.name for call in tool_calls) or "tool"
                self._status("tool_call", f"Calling {names}", step=step)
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
                    preview = result_text if len(result_text) < 160 else result_text[:157] + "..."
                    self._status("tool_result", f"{call.name} returned: {preview}", step=step)
            else:
                status = "max_steps"
                output = (
                    f"Stopped after {self.max_steps} steps without a final answer. "
                    "Inspect the trace and retry with a narrower task or a higher --max-steps."
                )
                messages.append({"role": "assistant", "content": output})
                self._status("max_steps", output, step=steps)
        except Exception as exc:  # noqa: BLE001 - convert unexpected failures into a result
            status = "error"
            output = f"Agent run failed: {exc}"
            self.tracer.record({"type": "error", "error": str(exc)})
            self._status("error", output)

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
            context_usage=estimate_breakdown(
                system_prompt=self.system_prompt,
                tools=tools,
                messages=messages,
                context_window=self.context_window,
                compact_at_tokens=self.compact_at_tokens,
                usage=usage_total,
            ),
            compacted=compacted,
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

    def _maybe_compact(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        compacted: bool,
    ) -> tuple[list[dict[str, Any]], bool]:
        breakdown = estimate_breakdown(
            system_prompt=self.system_prompt,
            tools=tools,
            messages=messages,
            context_window=self.context_window,
            compact_at_tokens=self.compact_at_tokens,
        )
        if not should_compact(breakdown, messages):
            return messages, compacted
        before = int(breakdown.get("used") or 0)
        compacted_messages, summary = compact_messages(messages, model=self.model)
        after_breakdown = estimate_breakdown(
            system_prompt=self.system_prompt,
            tools=tools,
            messages=compacted_messages,
            context_window=self.context_window,
            compact_at_tokens=self.compact_at_tokens,
        )
        after = int(after_breakdown.get("used") or 0)
        if after >= before or not summary:
            return messages, compacted
        self.tracer.record(
            {
                "type": "context_compacted",
                "before_tokens": before,
                "after_tokens": after,
                "summary": summary,
            }
        )
        self._status(
            "compacting",
            f"Compacted earlier context: {before} → {after} tokens",
        )
        return compacted_messages, True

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
            self._status("tool_call", f"Dry-run skipped {call.name}")
            return json.dumps(payload, ensure_ascii=False)

        if mutating and self.confirm is not None and not self.confirm(call):
            payload = {
                "ok": False,
                "error": "user_rejected",
                "message": f"User declined mutating tool {call.name}.",
            }
            self._status("tool_call", f"User declined {call.name}")
            return json.dumps(payload, ensure_ascii=False)

        self._status(
            "tool_call",
            f"Tool {call.name}({json.dumps(call.arguments, ensure_ascii=False)})",
        )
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

    def _natural_language_reply(
        self,
        messages: list[dict[str, Any]],
        tool_events: list[dict[str, Any]],
        usage_total: dict[str, int],
    ) -> str:
        """Ask the model for a chat reply, then fall back to a synthesized summary."""
        self._status("summarizing", "Summarizing tool results", step="summary")
        messages.append({"role": "user", "content": SUMMARY_PROMPT})
        try:
            response = self._complete(
                messages,
                None,
                step="summary",
                waiting_message=f"Waiting on {self.model.model} to summarize tool results",
            )
            _accumulate_usage(usage_total, response.usage)
            self.tracer.record(
                {
                    "type": "llm",
                    "step": "summary",
                    "content": response.content,
                    "reasoning": response.reasoning,
                    "tool_calls": [],
                    "fallback_parser": False,
                    "latency_ms": round(response.latency_ms, 2),
                    "usage": response.usage,
                    "finish_reason": response.finish_reason,
                }
            )
            text = (response.content or "").strip()
            if text and not looks_like_raw_json(text):
                return text
        except Exception as exc:  # noqa: BLE001 - still return a readable fallback
            self.tracer.record({"type": "error", "error": f"summary failed: {exc}"})
        return synthesize_tool_summary(tool_events)
