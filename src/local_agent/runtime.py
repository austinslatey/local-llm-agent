"""Shared agent runtime: identity, memory, skills, sessions, and intents."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from local_agent.config import Settings, load_settings
from local_agent.datadir import ensure_data_layout, resolve_data_dir
from local_agent.identity import AgentIdentity, load_identity
from local_agent.memory import MemoryStore, parse_remember_intent
from local_agent.sandbox.manager import SandboxManager
from local_agent.scheduler import Scheduler, parse_schedule_intent
from local_agent.sessions import append_turn, load_session, shared_preamble
from local_agent.skills import SkillStore, wants_skill_save
from local_agent.subagents import SubagentManager

TurnRunner = Callable[[str, list[dict[str, str]], str], str]


def capabilities_enabled() -> bool:
    return (os.environ.get("LOCAL_AGENT_CAPABILITIES") or "").strip().lower() in {"1", "true", "yes", "on"}


def memory_enabled_for(*, mock: bool = False, eval_mode: bool = False) -> bool:
    if mock or eval_mode:
        return False
    flag = (os.environ.get("LOCAL_AGENT_MEMORY") or "1").strip().lower()
    return flag not in {"0", "false", "no", "off"}


@dataclass
class TurnResult:
    output: str
    handled_intent: bool = False
    memories_written: list[str] = field(default_factory=list)
    skill_id: str | None = None
    preamble: str = ""


class AgentRuntime:
    """Owns durable agent state used by CLI, dashboard, connectors, and jobs."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        data_dir: Path | None = None,
        runner: TurnRunner | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.data_dir = ensure_data_layout(data_dir or getattr(self.settings, "data_dir", None) or resolve_data_dir())
        self.identity: AgentIdentity = load_identity(self.data_dir)
        self.memory = MemoryStore(self.data_dir)
        self.skills = SkillStore(self.data_dir)
        self.sandbox = SandboxManager(self.data_dir)
        self.subagents = SubagentManager(self.data_dir, sandbox=self.sandbox)
        self.scheduler = Scheduler(self.data_dir, runner=self._run_job, notifier=self._notify)
        self.runner = runner
        self._notifications: list[dict[str, Any]] = []

    def preamble_for(self, query: str) -> str:
        parts = [
            f"Agent identity: {self.identity.name} ({self.identity.agent_id[:8]}).",
            self.memory.retrieve_preamble(query),
            self.skills.retrieve_preamble(query),
            shared_preamble(self.data_dir),
        ]
        return "\n\n".join(part for part in parts if part)

    def handle_text(
        self,
        text: str,
        *,
        connector: str,
        chat_id: str,
        history: list[dict[str, str]] | None = None,
        mock: bool = False,
        persist: bool = True,
    ) -> TurnResult:
        prompt = (text or "").strip()
        if not prompt:
            raise ValueError("Message must not be empty.")
        session_history = history if history is not None else load_session(self.data_dir, connector, chat_id)

        remember = parse_remember_intent(prompt)
        if remember:
            record = self.memory.add(remember, kind="fact", importance=0.9, source=f"{connector}:{chat_id}")
            output = f"I'll remember that: {record.content}"
            if persist:
                self._persist_exchange(connector, chat_id, prompt, output)
            return TurnResult(output=output, handled_intent=True, memories_written=[record.id])

        schedule_text = parse_schedule_intent(prompt)
        if schedule_text:
            job = self.scheduler.add_from_text(schedule_text)
            output = (
                f"Scheduled `{job.prompt}` ({job.kind}). Next run: {job.next_run}. "
                "I'll only notify you if something meaningful happens or the job fails."
            )
            if persist:
                self._persist_exchange(connector, chat_id, prompt, output)
            return TurnResult(output=output, handled_intent=True)

        preamble = "" if mock or not memory_enabled_for(mock=mock) else self.preamble_for(prompt)
        if self.runner is None:
            output = self._default_runner(prompt, session_history, preamble)
        else:
            output = self.runner(prompt, session_history, preamble)

        written: list[str] = []
        skill_id = None
        if persist and not mock and memory_enabled_for(mock=mock):
            records = self.memory.extract_from_turn(prompt, output, source=f"{connector}:{chat_id}")
            written = [item.id for item in records]
            if wants_skill_save(prompt):
                skill = self.skills.extract_from_run(prompt, output, tool_names=["manual"], force=True)
                skill_id = skill.id if skill else None
            self._persist_exchange(connector, chat_id, prompt, output)
        elif persist:
            self._persist_exchange(connector, chat_id, prompt, output)
        return TurnResult(
            output=output,
            memories_written=written,
            skill_id=skill_id,
            preamble=preamble,
        )

    def after_successful_run(
        self,
        task: str,
        output: str,
        *,
        tool_names: list[str] | None = None,
        source: str = "run",
    ) -> None:
        if not memory_enabled_for():
            return
        self.memory.extract_from_turn(task, output, tool_names=tool_names, source=source)
        self.skills.extract_from_run(task, output, tool_names=tool_names)

    def start_background(self, *, telegram: bool = True) -> None:
        self.scheduler.start()
        from local_agent.connectors.gateway import Gateway
        from local_agent.connectors.registry import ConnectorHub

        gateway = getattr(self, "_gateway", None)
        if gateway is None:
            gateway = Gateway(self)
            self._gateway = gateway
        hub = ConnectorHub(gateway)
        if not telegram:
            hub.telegram.token = ""
        self._hub = hub
        self._telegram = hub.telegram
        hub.start()
        # Catch up any jobs that came due while the process was offline.
        self.scheduler.tick()

    def stop_background(self) -> None:
        self.scheduler.stop()
        hub = getattr(self, "_hub", None)
        if hub is not None:
            hub.stop()
        connector = getattr(self, "_telegram", None)
        if connector is not None:
            connector.stop()

    def snapshot(self) -> dict[str, Any]:
        telegram = getattr(self, "_telegram", None)
        return {
            "identity": self.identity.to_dict(),
            "data_dir": str(self.data_dir),
            "memory_count": self.memory.count(),
            "skills": [skill.to_dict() for skill in self.skills.list()],
            "jobs": [job.to_dict() for job in self.scheduler.list()],
            "subagents": [item.to_dict() for item in self.subagents.list()],
            "sandbox": self.sandbox.backends(),
            "telegram": telegram.status() if telegram is not None else {"configured": False, "running": False},
            "connectors": self.connector_statuses(),
            "capabilities": capabilities_enabled(),
            "service": _service_status(),
        }

    def connector_statuses(self) -> list[dict[str, Any]]:
        hub = getattr(self, "_hub", None)
        if hub is not None:
            return hub.statuses()
        from local_agent.connectors.gateway import Gateway
        from local_agent.connectors.registry import ConnectorHub

        return ConnectorHub(Gateway(self)).statuses()

    def _persist_exchange(self, connector: str, chat_id: str, user_text: str, assistant_text: str) -> None:
        append_turn(self.data_dir, connector=connector, chat_id=chat_id, role="user", content=user_text)
        append_turn(self.data_dir, connector=connector, chat_id=chat_id, role="assistant", content=assistant_text)

    def _run_job(self, prompt: str) -> str:
        result = self.handle_text(prompt, connector="scheduler", chat_id="jobs", persist=True)
        return result.output

    def _notify(self, event: dict[str, Any]) -> None:
        self._notifications.append(event)
        status = event.get("status")
        output = event.get("output") or ""
        text = f"Scheduled job {event.get('job_id')} {status}: {output[:500]}"
        preferred = (os.environ.get("LOCAL_AGENT_NOTIFY_CONNECTOR") or "").strip() or None
        hub = getattr(self, "_hub", None)
        if hub is not None and hub.notify(text, preferred=preferred):
            return
        connector = getattr(self, "_telegram", None)
        if connector is None or not getattr(connector, "configured", False):
            return
        chat = next(iter(sorted(connector.allowed_chats)), None)
        if not chat:
            return
        connector.send(chat, text)

    def _default_runner(self, prompt: str, history: list[dict[str, str]], preamble: str) -> str:
        # Gateway/CLI tests inject a runner. Live surfaces call the agent loop separately.
        if preamble:
            return f"{preamble}\n\n{prompt}"
        return prompt


def _service_status() -> dict[str, Any]:
    from local_agent.service import service_status

    try:
        return service_status()
    except Exception as exc:  # noqa: BLE001 - snapshot should still render
        return {"ok": False, "error": str(exc)}
