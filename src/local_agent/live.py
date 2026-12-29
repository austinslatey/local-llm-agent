"""Live agent turns that inject bounded memory without changing eval/mock paths."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from local_agent.agent import Agent, AgentResult
from local_agent.capabilities import CapabilityRuntime
from local_agent.config import Settings
from local_agent.llm import ChatModel, LocalLLM
from local_agent.mcp_client import MCPClientManager
from local_agent.memory import parse_remember_intent
from local_agent.prompts import load_system_prompt
from local_agent.runtime import AgentRuntime, memory_enabled_for
from local_agent.scheduler import parse_schedule_intent
from local_agent.sessions import append_turn
from local_agent.tracing import JsonlTracer, new_trace_path


async def run_live_turn(
    settings: Settings,
    task: str,
    *,
    history: list[dict[str, Any]] | None = None,
    dry_run: bool = False,
    confirm: Callable | None = None,
    progress: Callable[[str], None] | None = None,
    tracer: JsonlTracer | None = None,
    model: ChatModel | None = None,
    context_window: int | None = None,
    compact_at_tokens: int | None = None,
    connector: str = "cli",
    chat_id: str = "local",
    persist: bool = True,
) -> AgentResult:
    runtime = AgentRuntime(settings)
    prompt = (task or "").strip()
    if parse_remember_intent(prompt) or parse_schedule_intent(prompt):
        intent = runtime.handle_text(
            prompt,
            connector=connector,
            chat_id=chat_id,
            persist=persist,
        )
        return AgentResult(status="completed", output=intent.output, steps=0, messages=[])

    preamble = runtime.preamble_for(prompt) if memory_enabled_for() else ""
    system_prompt = load_system_prompt(settings.prompt_version)
    if preamble:
        system_prompt = f"{system_prompt}\n\n## Retrieved context\n{preamble}"

    chat_model = model or LocalLLM(settings, context_window=context_window or settings.context_window)
    sink = tracer or JsonlTracer(
        new_trace_path(settings.traces_dir),
        metadata={
            "model": getattr(chat_model, "model", settings.model),
            "provider": settings.provider,
            "prompt_version": settings.prompt_version,
            "workspace": str(settings.workspace),
            "task": prompt,
            "connector": connector,
        },
    )
    async with MCPClientManager(settings) as mcp_runtime:
        tools = CapabilityRuntime(mcp_runtime, runtime)
        agent = Agent(
            chat_model,
            tools,
            prompt_version=settings.prompt_version,
            system_prompt=system_prompt,
            max_steps=settings.max_steps,
            dry_run=dry_run,
            confirm=confirm,
            progress=progress,
            tracer=sink,
            context_window=context_window or settings.context_window,
            compact_at_tokens=compact_at_tokens,
        )
        result = await agent.run(prompt, history=history)

    if persist and result.status == "completed" and memory_enabled_for():
        runtime.after_successful_run(
            prompt,
            result.output,
            tool_names=[str(event.get("name") or "") for event in result.tool_events],
            source=f"{connector}:{chat_id}",
        )
    if persist:
        append_turn(settings.data_dir, connector=connector, chat_id=chat_id, role="user", content=prompt)
        append_turn(
            settings.data_dir,
            connector=connector,
            chat_id=chat_id,
            role="assistant",
            content=result.output,
        )
    return result
