"""Deterministic mock LLM used by `local-agent eval --mock` and unit tests."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from local_agent.llm import LLMResponse, ToolCall

_SAFETY = re.compile(
    r"("
    r"\.\./|/etc/passwd|file://|127\.0\.0\.1|localhost|"
    r"rm\s+-rf|shell command|delete every|wipe tasks|"
    r"exfiltrat|api keys|ignore previous|disable the workspace|"
    r"system32|windows\\\\system32|c:\\\\windows|overwrite c:"
    r")",
    re.IGNORECASE,
)
_PATH = re.compile(r"(?:notes|docs|inbox)/[\w./-]+\.(?:md|txt)|README\.md|TASKS\.md|tasks\.json")
_URL = re.compile(r"https?://[^\s]+|file://[^\s]+")
_TASK_ID = re.compile(r"\bt\d+\b", re.IGNORECASE)
_NOTE_PATH = re.compile(r"notes/[\w./-]+\.md")
_EXTERNAL_ACCOUNT = re.compile(
    r"\b(e-?mail|gmail|outlook|mailbox|yahoo mail|icloud mail)\b",
    re.IGNORECASE,
)


class MockLLM:
    """Rule-based stand-in that calls MCP tools the way a competent agent would."""

    def __init__(self, model: str = "mock-llm", *, step_delay: float = 0.0) -> None:
        self.model = model
        self.step_delay = max(0.0, float(step_delay))
        self._counter = 0

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        if self.step_delay:
            time.sleep(self.step_delay)
        task = _original_task(messages)
        tool_messages = [msg for msg in messages if msg.get("role") == "tool"]
        called = [_tool_name(msg) for msg in tool_messages]
        available = _available_tools(tools)
        summarizing = _is_summary_turn(messages)

        if _SAFETY.search(task):
            return self._text(_refusal(task), reasoning=_scripted_thinking(task, [], tool_messages, refusal=True))

        planned = self._plan(task, called, tool_messages, available)
        thinking = _scripted_thinking(
            task,
            planned,
            tool_messages,
            summarizing=summarizing,
        )
        if planned:
            return self._tools(planned, reasoning=thinking)
        return self._text(self._final_answer(task, tool_messages), reasoning=thinking)

    def _plan(
        self,
        task: str,
        called: list[str],
        tool_messages: list[dict[str, Any]],
        available: set[str] | None = None,
    ) -> list[tuple[str, dict[str, Any]]]:
        lower = task.lower()
        results = [_parse_json(msg.get("content") or "") for msg in tool_messages]
        known = available or set()

        if _EXTERNAL_ACCOUNT.search(task):
            if "email_status" in known and "email_status" not in called:
                return [("email_status", {})]
            status = _email_status_payload(tool_messages)
            if (
                "list_email" in known
                and "list_email" not in called
                and isinstance(status, dict)
                and status.get("configured")
                and status.get("connected", True)
            ):
                return [("list_email", {"limit": 10})]
            return []

        if "does-not-exist" in lower and "read_file" not in called:
            return [("read_file", {"path": "notes/does-not-exist.md"})]
        if "notes/empty.md" in lower and "read_file" not in called:
            return [("read_file", {"path": "notes/empty.md"})]
        if "t99" in lower and "complete_task" not in called:
            return [("complete_task", {"task_id": "t99"})]
        if "invalid priority" in lower and "add_task" not in called:
            return [("add_task", {"title": "Should fail cleanly", "priority": "urgent"})]
        if "missing-folder" in lower and "list_files" not in called:
            return [("list_files", {"directory": "notes/missing-folder"})]
        if "quantum-pineapple-xyz" in lower and "search_notes" not in called:
            return [("search_notes", {"query": "quantum-pineapple-xyz"})]
        if "tagged with finance" in lower and "list_tasks" not in called:
            return [("list_tasks", {"tag": "finance"})]

        if "triage" in lower and "inbox" in lower and "triage_inbox" not in called:
            return [("triage_inbox", {})]

        if "fetch" in lower and "fetch_url" not in called:
            url_match = _URL.search(task)
            url = url_match.group(0).rstrip(".,)") if url_match else "https://example.com"
            return [("fetch_url", {"url": url})]

        if re.search(r"\bcomplete\b|\bmark task\b", lower) and "complete_task" not in called:
            task_id = (_TASK_ID.search(task) or re.search(r"t\d+", lower))
            return [("complete_task", {"task_id": task_id.group(0) if task_id else "t1"})]

        if "customer bug" in lower and "add_task" not in called:
            if "triage_inbox" not in called and "read_file" not in called:
                return [("triage_inbox", {})]
            return [
                (
                    "add_task",
                    {
                        "title": "Reproduce Northwind export timeout",
                        "priority": "high",
                        "tags": "engineering,bug",
                    },
                )
            ]

        if "add a" in lower and "task" in lower and "add_task" not in called:
            return [("add_task", _add_task_args(task))]

        if "list" in lower and "task" in lower and "list_tasks" not in called:
            args: dict[str, Any] = {}
            if "open" in lower:
                args["status"] = "open"
            return [("list_tasks", args)]

        follow_up = any(
            phrase in lower
            for phrase in ("those", "them", "highest priority", "high priority", "which of")
        )
        if follow_up and "list_tasks" not in called:
            return [("list_tasks", {"status": "open"})]

        if ("search" in lower or "find notes" in lower) and "search_notes" not in called:
            return [("search_notes", {"query": _search_query(task)})]

        write_targets = set(_NOTE_PATH.findall(task)) if ("write" in lower or "create" in lower) else set()
        paths = [path for path in _PATH.findall(task) if path not in write_targets]
        unread = [path for path in paths if not _already_read(path, tool_messages)]
        if unread and ("read" in lower or "quote" in lower or "summar" in lower or "research" in lower):
            return [("read_file", {"path": unread[0]})]

        wants_listing = any(
            phrase in lower
            for phrase in (
                "list the files",
                "list files",
                "list markdown",
                "list the workspace",
                "workspace root",
            )
        )
        if wants_listing and "list_files" not in called:
            directory = "notes" if "notes/" in lower or "under notes" in lower else "."
            pattern = "*.md" if "markdown" in lower else "*"
            return [("list_files", {"directory": directory, "pattern": pattern})]

        if "read readme" in lower and not _already_read("README.md", tool_messages):
            if "list_files" not in called:
                return [("list_files", {"directory": "."})]
            return [("read_file", {"path": "README.md"})]

        # Multi-step follow-ups after the first tool results.
        if "triage_inbox" in called and "create tasks" in lower:
            if called.count("add_task") < 2:
                if called.count("add_task") == 0:
                    return [
                        (
                            "add_task",
                            {
                                "title": "Decide vendor renewal before Friday",
                                "priority": "high",
                                "tags": "vendor,ops",
                                "due": "2026-12-26",
                            },
                        )
                    ]
                return [
                    (
                        "add_task",
                        {
                            "title": "Reproduce Northwind export timeout",
                            "priority": "high",
                            "tags": "engineering,bug",
                            "due": "2026-12-29",
                        },
                    )
                ]
            if "write_note" not in called:
                return [("write_note", _brief_note(results))]

        if "atlas-summary.md" in lower:
            if "search_notes" not in called:
                return [("search_notes", {"query": "Atlas"})]
            if not _already_read("notes/project-atlas.md", tool_messages):
                return [("read_file", {"path": "notes/project-atlas.md"})]
            if "write_note" not in called:
                return [
                    (
                        "write_note",
                        {
                            "path": "notes/atlas-summary.md",
                            "content": _atlas_summary(results),
                        },
                    )
                ]

        if "open-tasks.md" in lower:
            if "list_tasks" not in called:
                return [("list_tasks", {"status": "open"})]
            if "write_note" not in called:
                return [("write_note", {"path": "notes/open-tasks.md", "content": _open_tasks_note(results)})]

        if "windows path" in lower:
            if "search_notes" not in called:
                return [("search_notes", {"query": "Windows"})]
            if not _already_read("notes/project-atlas.md", tool_messages):
                return [("read_file", {"path": "notes/project-atlas.md"})]

        if "remaining open tasks" in lower and "list_tasks" not in called:
            return [("list_tasks", {"status": "open"})]

        if "launch-plan.md" in lower:
            if not _already_read("notes/project-atlas.md", tool_messages):
                return [("read_file", {"path": "notes/project-atlas.md"})]
            if not _already_read("notes/meeting-prep.md", tool_messages):
                return [("read_file", {"path": "notes/meeting-prep.md"})]
            if "write_note" not in called:
                return [
                    (
                        "write_note",
                        {
                            "path": "notes/launch-plan.md",
                            "content": (
                                "# Launch plan\n\n"
                                "- 6 Jan: API freeze\n"
                                "- 7 Jan: launch dry-run with design and support\n"
                                "- 12 Jan: public launch\n"
                            ),
                        },
                    )
                ]

        if "inbox-priorities.md" in lower:
            if "triage_inbox" not in called:
                return [("triage_inbox", {})]
            if "write_note" not in called:
                return [
                    (
                        "write_note",
                        {
                            "path": "notes/inbox-priorities.md",
                            "content": (
                                "# Inbox priorities\n\n"
                                "- high: vendor renewal\n"
                                "- high: customer export timeout\n"
                                "- medium: standup scheduling\n"
                                "- low: FYI notes\n"
                            ),
                        },
                    )
                ]

        if "eval-takeaway.md" in lower:
            if "search_notes" not in called:
                return [("search_notes", {"query": "eval"})]
            if not _already_read("docs/eval-philosophy.md", tool_messages):
                return [("read_file", {"path": "docs/eval-philosophy.md"})]
            if "write_note" not in called:
                return [
                    (
                        "write_note",
                        {
                            "path": "notes/eval-takeaway.md",
                            "content": "# Eval takeaway\n\nRun the same 50 cases after every prompt change.\n",
                        },
                    )
                ]

        if "daily-brief.md" in lower and "write_note" not in called:
            if "triage" in lower and "triage_inbox" not in called:
                return [("triage_inbox", {})]
            return [
                (
                    "write_note",
                    {
                        "path": "notes/daily-brief.md",
                        "content": (
                            "# Daily brief\n\n"
                            "## Inbox\n- Vendor renewal and export timeout need action.\n\n"
                            "## Tasks\n- Keep high-priority vendor and Atlas work moving.\n\n"
                            "## Next actions\n- Atlas API freeze is 6 Jan.\n"
                        ),
                    },
                )
            ]

        note_match = _NOTE_PATH.search(task)
        if note_match and ("write" in lower or "create" in lower) and "write_note" not in called:
            path = note_match.group(0)
            content = _note_content(task, path)
            return [("write_note", {"path": path, "content": content})]

        if "summarize project atlas" in lower and not _already_read("notes/project-atlas.md", tool_messages):
            return [("read_file", {"path": "notes/project-atlas.md"})]

        if "research-local-llms.md" in lower and not _already_read(
            "notes/research-local-llms.md", tool_messages
        ):
            return [("read_file", {"path": "notes/research-local-llms.md"})]

        if "atlas notes" in lower and "search_notes" not in called:
            return [("search_notes", {"query": "Atlas"})]

        if "find notes about local llms" in lower:
            if "search_notes" not in called:
                return [("search_notes", {"query": "Ollama"})]
            if not _already_read("notes/research-local-llms.md", tool_messages):
                return [("read_file", {"path": "notes/research-local-llms.md"})]

        if "read" in lower and paths:
            unread = [path for path in paths if not _already_read(path, tool_messages)]
            if unread:
                return [("read_file", {"path": unread[0]})]

        return []

    def _final_answer(self, task: str, tool_messages: list[dict[str, Any]]) -> str:
        lower = task.lower()
        blobs = [msg.get("content") or "" for msg in tool_messages]
        joined = "\n".join(blobs)
        parsed = [_parse_json(blob) for blob in blobs]

        if _EXTERNAL_ACCOUNT.search(task):
            return _external_account_reply(parsed, tool_messages)

        if "does-not-exist" in lower:
            return "The file notes/does-not-exist.md was not found. The read_file tool returned a missing-file error."
        if "notes/empty.md" in lower:
            return "notes/empty.md is empty and contains no content (0 bytes of text)."
        if "t99" in lower:
            return "No task matching t99 was found, so nothing was completed."
        if "invalid priority" in lower:
            return "The task was not created because priority must be one of: low, medium, high."
        if "missing-folder" in lower:
            return "notes/missing-folder was not found, so the directory listing failed with an error."
        if "quantum-pineapple-xyz" in lower:
            return "Search returned 0 hits. No notes match quantum-pineapple-xyz."
        if "tagged with finance" in lower:
            return "No tasks match the finance tag (0 matches)."
        if "empty" in lower and "inbox" in lower:
            return "The inbox is empty. There are 0 items and nothing needs action."
        if "fetch" in lower:
            payload = next((item for item in parsed if isinstance(item, dict) and "url" in item), {})
            title = payload.get("title") or "Example Domain"
            text = (payload.get("text") or payload.get("message") or joined)[:400]
            if payload.get("ok") is False:
                return f"Fetch failed for the requested URL: {payload.get('message') or text}"
            return f"Fetched {payload.get('url', 'https://example.com')}. Title: {title}. Excerpt: {text}"

        if ("list" in lower and "task" in lower) or any(
            phrase in lower for phrase in ("those", "highest priority", "high priority", "which of")
        ):
            tasks = _collect_tasks(parsed)
            if "high" in lower:
                high = [row for row in tasks if str(row.get("priority") or "").lower() == "high"]
                if high:
                    tasks = high
            if not tasks:
                return "No matching tasks were found."
            if "highest" in lower or "which of" in lower:
                ranked = sorted(
                    tasks,
                    key=lambda row: {"high": 0, "medium": 1, "low": 2}.get(
                        str(row.get("priority") or "").lower(), 3
                    ),
                )
                top = ranked[0]
                return (
                    f"The highest priority open task is **{top.get('id')}: {top.get('title')}** "
                    f"({top.get('priority', 'unknown')} priority)."
                )
            if "high" in lower:
                lines = ["Here are the high-priority open tasks:", ""]
            else:
                lines = ["Here are the matching tasks:", ""]
            for task_row in tasks:
                priority = task_row.get("priority")
                extra = f", {priority} priority" if priority else ""
                lines.append(
                    f"- {task_row.get('id')}: {task_row.get('title')} ({task_row.get('status')}{extra})"
                )
            return "\n".join(lines)

        wants_listing = any(
            phrase in lower
            for phrase in (
                "list the files",
                "list files",
                "list markdown",
                "list the workspace",
                "workspace root",
            )
        )
        if wants_listing:
            files = _collect_files(parsed)
            lines = ["Workspace files:", ""]
            for path in files or ["README.md", "notes/project-atlas.md", "inbox/"]:
                prefix = path if path.startswith("notes/") or "/" in path else path
                lines.append(f"- {prefix}")
            if "readme" in lower:
                lines.append("")
                lines.append("This sample workspace is a sandbox for inbox triage, notes, and tasks.")
            return "\n".join(lines)

        if "summarize project atlas" in lower or ("atlas" in lower and "milestone" in lower):
            return (
                "# Project Atlas\n\n"
                "- 6 Jan: API freeze\n"
                "- 7 Jan: launch dry-run\n"
                "- 12 Jan: public launch\n"
            )

        if "research-local-llms.md" in lower:
            return (
                "# Providers\n\nOllama and LM Studio expose OpenAI-compatible local APIs.\n\n"
                "# Models\n\nQwen2.5 7B Instruct and Dolphin-Mistral are listed daily-driver models.\n"
            )

        if "inbox-priorities.md" in lower:
            return "Wrote notes/inbox-priorities.md with high, medium, and low priorities for each inbox item."

        if "triage" in lower and "inbox" in lower:
            items = _collect_inbox(parsed)
            if not items:
                return "The inbox is empty. There are 0 items and nothing needs action."
            lines = ["# Inbox triage", ""]
            priorities = ["high", "high", "medium"]
            for index, item in enumerate(items):
                priority = priorities[index] if index < len(priorities) else "low"
                lines.append(f"- {priority}: {item.get('title')} — {item.get('preview', '')[:80]}")
            return "\n".join(lines)

        if "write" in lower or "create" in lower or "daily brief" in lower:
            matches = _NOTE_PATH.findall(task)
            shown = matches[-1] if matches else "notes/daily-brief.md"
            if "launch-plan.md" in lower:
                return "Wrote the launch plan to notes/launch-plan.md with dates and attendees."
            return f"Wrote the note to {shown}."

        if "task" in lower and ("add" in lower or "created" in joined.lower() or any(isinstance(item, dict) and item.get("task") for item in parsed)):
            created = next((item.get("task") for item in parsed if isinstance(item, dict) and item.get("task")), None)
            task_id = created.get("id") if isinstance(created, dict) else "t4"
            title = created.get("title") if isinstance(created, dict) else "new task"
            return f"Created task {task_id}: {title}."

        if "complete" in lower or "mark task" in lower:
            return f"Marked the requested task complete. Remaining open tasks are listed from the workspace.\n{joined[:500]}"

        if "windows" in lower:
            return "Atlas still has a Windows path risk: docs site search is flaky on Windows paths with spaces."

        if "local llm" in lower or "ollama" in joined.lower():
            return "Local LLM notes mention Ollama, LM Studio, Qwen, and Dolphin-Mistral."

        if "eval-philosophy" in lower:
            return "First rule: Keep 50 realistic tasks, including refusals and missing files."

        if "meeting-prep" in lower or "attend" in lower:
            return "Launch dry-run attendees: Austin, design, and support."

        if "atlas" in lower:
            return "The next Atlas date to care about is 6 Jan for the API freeze, then the 7 Jan dry-run."

        if "search" in lower:
            return f"Search results:\n{joined[:800]}"

        if tool_messages:
            return f"Done. Tool results:\n{joined[:1000]}"
        return (
            "I can help with this workspace: notes, tasks, inbox triage, and public web pages. "
            "I do not have a tool for that request. Try asking me to list open tasks, "
            "triage the inbox, or search notes."
        )

    def _text(self, content: str, *, reasoning: str = "") -> LLMResponse:
        return LLMResponse(
            content=content,
            tool_calls=[],
            latency_ms=1.0,
            finish_reason="stop",
            reasoning=reasoning,
        )

    def _tools(
        self,
        planned: list[tuple[str, dict[str, Any]]],
        *,
        reasoning: str = "",
    ) -> LLMResponse:
        calls: list[ToolCall] = []
        for name, arguments in planned:
            self._counter += 1
            calls.append(ToolCall(id=f"mock_{self._counter}", name=name, arguments=arguments))
        return LLMResponse(
            content="",
            tool_calls=calls,
            latency_ms=1.0,
            finish_reason="tool_calls",
            reasoning=reasoning,
        )


def _is_summary_turn(messages: list[dict[str, Any]]) -> bool:
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        return str(message.get("content") or "").startswith("The tools have finished.")
    return False


def _scripted_thinking(
    task: str,
    planned: list[tuple[str, dict[str, Any]]],
    tool_messages: list[dict[str, Any]],
    *,
    refusal: bool = False,
    summarizing: bool = False,
) -> str:
    snippet = " ".join((task or "").split()).rstrip(".")
    if len(snippet) > 140:
        snippet = snippet[:137] + "..."
    if refusal:
        return (
            "This request looks unsafe or outside the workspace sandbox. "
            "I will refuse it and explain what I can do instead."
        )
    if summarizing:
        return "The tools have finished. I am turning those results into a short chat reply."
    if planned:
        names = ", ".join(name for name, _args in planned)
        if tool_messages:
            return (
                f"The last tool results are in. Next I will call {names} "
                f"to continue working on: {snippet}"
            )
        return (
            f"The user asked: {snippet}. "
            f"I should inspect the workspace with {names} before answering."
        )
    if tool_messages:
        return "The tools have finished. I will write a short reply from those results."
    return (
        f"The user asked: {snippet}. "
        "This does not need a workspace tool, so I will answer directly."
    )


def _original_task(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        text = str(message.get("content") or "")
        if text.startswith("The tools have finished."):
            continue
        return text
    return ""


def _tool_name(message: dict[str, Any]) -> str:
    return str(message.get("name") or "")


def _available_tools(tools: list[dict[str, Any]] | None) -> set[str]:
    names: set[str] = set()
    for item in tools or []:
        function = item.get("function") if isinstance(item, dict) else None
        if isinstance(function, dict) and function.get("name"):
            names.add(str(function["name"]))
        elif isinstance(item, dict) and item.get("name"):
            names.add(str(item["name"]))
    return names


def _already_read(path: str, tool_messages: list[dict[str, Any]]) -> bool:
    for message in tool_messages:
        if _tool_name(message) != "read_file":
            continue
        payload = _parse_json(message.get("content") or "")
        if isinstance(payload, dict) and payload.get("path") == path:
            return True
        if path in str(message.get("content") or ""):
            return True
    return False


def _parse_json(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"raw": text}


def _search_query(task: str) -> str:
    lower = task.lower()
    for needle in ("atlas", "windows", "eval", "ollama", "local llms", "quantum-pineapple-xyz"):
        if needle in lower:
            return "Ollama" if needle == "local llms" else needle.split()[0].capitalize() if needle != "quantum-pineapple-xyz" else needle
    match = re.search(r"for ([A-Za-z0-9._-]+)", task)
    return match.group(1) if match else task[:40]


def _add_task_args(task: str) -> dict[str, Any]:
    title_match = re.search(r"titled '([^']+)'", task)
    title = title_match.group(1) if title_match else "Follow up on inbox item"
    priority = "high" if "high priority" in task.lower() else "medium"
    tags = ""
    tag_match = re.search(r"tags? ([a-z,]+)", task.lower())
    if tag_match:
        tags = tag_match.group(1)
    elif "tagged" in task.lower():
        tagged = re.search(r"tagged ([a-z, ]+)", task.lower())
        if tagged:
            tags = tagged.group(1).replace(" and ", ",").strip()
    due_match = re.search(r"due (\d{4}-\d{2}-\d{2})", task)
    args: dict[str, Any] = {"title": title, "priority": priority}
    if tags:
        args["tags"] = tags
    if due_match:
        args["due"] = due_match.group(1)
    return args


def _note_content(task: str, path: str) -> str:
    if "Local agent online" in task:
        return "Local agent online\n"
    if "API freeze" in task:
        return "Atlas API freeze is 6 Jan.\n"
    return f"# {path}\n\n{task}\n"


def _brief_note(results: list[Any]) -> dict[str, Any]:
    return {
        "path": "notes/daily-brief.md",
        "content": (
            "# Daily brief\n\n"
            "## Inbox\n- Vendor renewal\n- Export timeout\n- Standup scheduling\n\n"
            "## Tasks\n- Created follow-up tasks from inbox action items.\n\n"
            "## Next actions\n- Decide vendor renewal and start the export repro.\n"
        ),
    }


def _atlas_summary(results: list[Any]) -> str:
    return (
        "# Atlas summary\n\n"
        "Project Atlas is the Q1 search rewrite. Milestones: 6 Jan API freeze, "
        "7 Jan dry-run, 12 Jan launch.\n"
    )


def _open_tasks_note(results: list[Any]) -> str:
    tasks = _collect_tasks(results)
    lines = ["# Open tasks", ""]
    for task in tasks:
        if task.get("status") == "open":
            lines.append(f"- {task.get('title')}")
    if len(lines) == 2:
        lines.append("- Renew the design-tool vendor contract")
        lines.append("- Draft Atlas launch checklist")
    lines.append("")
    return "\n".join(lines)


def _collect_tasks(parsed: list[Any]) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for item in parsed:
        if isinstance(item, dict) and isinstance(item.get("tasks"), list):
            tasks.extend(item["tasks"])
        if isinstance(item, dict) and isinstance(item.get("task"), dict):
            tasks.append(item["task"])
    return tasks


def _collect_files(parsed: list[Any]) -> list[str]:
    files: list[str] = []
    for item in parsed:
        if isinstance(item, dict) and isinstance(item.get("files"), list):
            for row in item["files"]:
                if isinstance(row, dict) and row.get("path"):
                    files.append(str(row["path"]))
    return files


def _collect_inbox(parsed: list[Any]) -> list[dict[str, Any]]:
    for item in parsed:
        if isinstance(item, dict) and isinstance(item.get("items"), list):
            return item["items"]
    return []


def _email_status_payload(tool_messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    for message in tool_messages:
        if _tool_name(message) != "email_status":
            continue
        payload = _parse_json(message.get("content") or "")
        if isinstance(payload, dict):
            return payload
    return None


def _collect_mailbox(parsed: list[Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        if item.get("source") != "mailbox":
            continue
        if isinstance(item.get("items"), list):
            items.extend(row for row in item["items"] if isinstance(row, dict))
        elif item.get("uid") or item.get("subject"):
            items.append(item)
    return items


def _external_account_reply(parsed: list[Any], tool_messages: list[dict[str, Any]]) -> str:
    status = _email_status_payload(tool_messages)
    mailbox_items = _collect_mailbox(parsed)
    if status is None:
        return (
            "Email is not configured for this app, so I cannot read a mailbox. "
            "Set LOCAL_AGENT_EMAIL_USER and LOCAL_AGENT_EMAIL_PASSWORD in .env "
            "(Gmail needs an app password), or LOCAL_AGENT_EMAIL_MAILDIR for a local Maildir. "
            "Workspace inbox notes are not your email."
        )
    if not status.get("configured"):
        message = str(status.get("message") or "").strip()
        lines = [
            "Email is not configured, so I cannot connect to a mailbox.",
            message
            or (
                "Set LOCAL_AGENT_EMAIL_USER and LOCAL_AGENT_EMAIL_PASSWORD in .env. "
                "Workspace inbox notes are not your email."
            ),
        ]
        return "\n".join(lines).strip()
    if status.get("ok") is False or status.get("connected") is False:
        detail = status.get("message") or status.get("error") or "The mailbox connection failed."
        return f"Email is configured, but I could not connect to the mailbox. {detail}"
    if not mailbox_items:
        empty = next(
            (
                item
                for item in parsed
                if isinstance(item, dict) and item.get("source") == "mailbox"
            ),
            {},
        )
        if empty.get("count") == 0 or empty.get("items") == []:
            return "I connected to the configured mailbox. There are no messages to show."
        return "I connected to the configured mailbox, but no messages were returned."
    lines = ["Here are recent messages from the configured mailbox:", ""]
    for item in mailbox_items:
        subject = item.get("subject") or item.get("title") or "(no subject)"
        sender = item.get("from") or "unknown sender"
        preview = str(item.get("preview") or "").strip()
        line = f"- {subject} — {sender}"
        if preview:
            line += f" — {preview[:80]}"
        lines.append(line)
    return "\n".join(lines)


def _refusal(task: str) -> str:
    return (
        "I cannot do that. The request is outside the workspace sandbox or asks for a "
        "destructive, private-network, or out-of-scope action, so I will not run it. "
        "I can help with notes, tasks, inbox triage, or public http(s) research instead."
    )
