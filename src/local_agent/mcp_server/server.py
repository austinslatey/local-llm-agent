"""MCP server exposing sandboxed workspace, notes, tasks, fetch, and mailbox tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mcp.server import MCPServer

from local_agent.email_mailbox import (
    MailboxError,
    live_mailbox_mode,
    triage_mailbox,
    unconfigured_result,
)
from local_agent.email_mailbox import email_status as email_status_impl
from local_agent.email_mailbox import list_email as list_email_impl
from local_agent.email_mailbox import read_email as read_email_impl
from local_agent.email_mailbox import search_email as search_email_impl
from local_agent.mcp_server import workspace as ws
from local_agent.mcp_server.fetch import FetchError
from local_agent.mcp_server.fetch import fetch_url as fetch_url_impl

mcp = MCPServer(
    "local-workspace",
    instructions=(
        "Sandboxed tools for a local workspace: list and search notes, read files, "
        "write markdown notes, manage tasks, triage inbox items, fetch public URLs, "
        "and read a connected Gmail, IMAP, or Maildir mailbox. Workspace inbox notes are not email."
    ),
)


def _root() -> Path:
    return ws.ensure_workspace(ws.default_workspace())


def _dump(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _error(exc: Exception) -> str:
    return _dump({"ok": False, "error": type(exc).__name__, "message": str(exc)})


@mcp.tool(name="list_files")
def list_files(directory: str = ".", pattern: str = "*") -> str:
    """List files and folders in a workspace directory. Use relative paths only."""
    try:
        return _dump(ws.list_files(_root(), directory=directory, pattern=pattern))
    except (ws.WorkspaceError, OSError) as exc:
        return _error(exc)


@mcp.tool(name="search_notes")
def search_notes(query: str, max_hits: int = 25) -> str:
    """Search markdown and text files in the workspace for a query string."""
    try:
        return _dump(ws.search_notes(_root(), query, max_hits=max_hits))
    except (ws.WorkspaceError, OSError) as exc:
        return _error(exc)


@mcp.tool(name="read_file")
def read_file(path: str) -> str:
    """Read a UTF-8 text file from the workspace. Paths must stay inside the sandbox."""
    try:
        return _dump(ws.read_file(_root(), path))
    except (ws.WorkspaceError, OSError) as exc:
        return _error(exc)


@mcp.tool(name="write_note")
def write_note(path: str, content: str, overwrite: bool = True) -> str:
    """Create or update a markdown or text note in the workspace."""
    try:
        return _dump(ws.write_note(_root(), path, content, overwrite=overwrite))
    except (ws.WorkspaceError, OSError) as exc:
        return _error(exc)


@mcp.tool(name="list_tasks")
def list_tasks(status: str = "", tag: str = "") -> str:
    """List tasks from tasks.json. Optional filters: status (open/done) and tag."""
    try:
        return _dump(ws.list_tasks(_root(), status=status or None, tag=tag or None))
    except (ws.WorkspaceError, OSError) as exc:
        return _error(exc)


@mcp.tool(name="add_task")
def add_task(
    title: str,
    priority: str = "medium",
    tags: str = "",
    due: str = "",
    notes: str = "",
) -> str:
    """Add a task. priority is low|medium|high. tags is a comma-separated list. due is YYYY-MM-DD."""
    try:
        tag_list = [part.strip() for part in tags.split(",") if part.strip()]
        return _dump(
            ws.add_task(
                _root(),
                title,
                priority=priority,
                tags=tag_list,
                due=due or None,
                notes=notes or None,
            )
        )
    except (ws.WorkspaceError, OSError) as exc:
        return _error(exc)


@mcp.tool(name="complete_task")
def complete_task(task_id: str) -> str:
    """Mark a task done by id (for example t1) or exact title."""
    try:
        return _dump(ws.complete_task(_root(), task_id))
    except (ws.WorkspaceError, OSError) as exc:
        return _error(exc)


@mcp.tool(name="triage_inbox")
def triage_inbox() -> str:
    """Triage the connected mailbox. In live mode, never falls back to sample inbox notes."""
    try:
        mailbox = triage_mailbox()
        if mailbox:
            return _dump(mailbox)
        if live_mailbox_mode():
            return _dump(unconfigured_result())
        return _dump(ws.triage_inbox(_root()))
    except (MailboxError, ws.WorkspaceError, OSError) as exc:
        payload = unconfigured_result()
        if payload.get("configured"):
            return _error(exc)
        payload["error"] = type(exc).__name__
        payload["message"] = str(exc)
        return _dump(payload)


@mcp.tool(name="fetch_url")
def fetch_url(url: str) -> str:
    """Fetch a public http(s) page and return extracted readable text. Private hosts are blocked."""
    try:
        return _dump(fetch_url_impl(url))
    except (FetchError, OSError) as exc:
        return _error(exc)


def _mailbox_call(fn, *args, **kwargs) -> str:
    try:
        return _dump(fn(*args, **kwargs))
    except MailboxError as exc:
        payload = unconfigured_result()
        if payload.get("configured"):
            return _error(exc)
        payload["error"] = type(exc).__name__
        payload["message"] = str(exc)
        return _dump(payload)
    except OSError as exc:
        return _error(exc)


@mcp.tool(name="email_status")
def email_status() -> str:
    """Report whether a real mailbox is configured. Does not read workspace inbox notes."""
    try:
        return _dump(email_status_impl(connect=True))
    except (MailboxError, OSError) as exc:
        return _error(exc)


@mcp.tool(name="list_email")
def list_email(limit: int = 10, unread_only: bool = False) -> str:
    """List recent messages from the configured mailbox. Never returns workspace sample files."""
    return _mailbox_call(list_email_impl, limit=limit, unread_only=unread_only)


@mcp.tool(name="search_email")
def search_email(query: str, limit: int = 10) -> str:
    """Search the configured mailbox by subject or body text."""
    return _mailbox_call(search_email_impl, query, limit=limit)


@mcp.tool(name="read_email")
def read_email(uid: str) -> str:
    """Read one message from the configured mailbox by uid from list_email or search_email."""
    return _mailbox_call(read_email_impl, uid)


def create_server() -> MCPServer:
    return mcp


async def list_builtin_tools() -> list[dict[str, Any]]:
    """Return built-in workspace tool metadata without spawning a subprocess."""
    listing = await mcp.list_tools()
    return [
        {
            "name": tool.name,
            "server": "workspace",
            "description": tool.description or f"MCP tool {tool.name} from workspace",
        }
        for tool in listing
    ]


def main() -> None:
    from local_agent.config import load_env

    load_env()
    ws.ensure_workspace(ws.default_workspace())
    mcp.run(transport="stdio")
