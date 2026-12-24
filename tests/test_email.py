"""Mailbox configuration, Maildir reads, IMAP reads, and mock email replies."""

from __future__ import annotations

import json
import mailbox
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mcp import Client

from local_agent.agent import Agent
from local_agent.config import load_settings
from local_agent.email_mailbox import (
    MailboxError,
    email_status,
    infer_imap_host,
    list_email,
    load_email_settings,
    read_email,
    search_email,
)
from local_agent.mcp_server.server import mcp
from local_agent.mock_llm import MockLLM
from local_agent.web.app import create_app


def _write_message(
    box: mailbox.Maildir,
    *,
    subject: str,
    sender: str,
    body: str,
    date: str = "Tue, 22 Dec 2026 10:00:00 +0000",
) -> None:
    message = EmailMessage()
    message["From"] = sender
    message["To"] = "austin@example.com"
    message["Subject"] = subject
    message["Date"] = date
    message.set_content(body)
    box.add(message)


@pytest.fixture
def maildir_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "Maildir"
    box = mailbox.Maildir(path, create=True)
    _write_message(
        box,
        subject="Real vendor renewal",
        sender="finance@real-mailbox.example",
        body="This message came from the configured Maildir, not the workspace.",
    )
    _write_message(
        box,
        subject="Lunch plans",
        sender="friend@real-mailbox.example",
        body="Are you free Thursday?",
        date="Wed, 23 Dec 2026 12:00:00 +0000",
    )
    box.close()
    monkeypatch.setenv("LOCAL_AGENT_EMAIL_MAILDIR", str(path))
    return path


def test_unconfigured_status_does_not_claim_a_mailbox() -> None:
    status = email_status(connect=True)
    assert status["configured"] is False
    assert status["connected"] is False
    assert "not configured" in status["message"].lower()
    assert load_email_settings() is None
    with pytest.raises(MailboxError, match="not configured"):
        list_email()


def test_gmail_host_is_inferred_from_user(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_AGENT_EMAIL_USER", "austin@gmail.com")
    monkeypatch.setenv("LOCAL_AGENT_EMAIL_PASSWORD", "app-password")
    settings = load_email_settings()
    assert settings is not None
    assert settings.host == "imap.gmail.com"
    assert infer_imap_host("austin@gmail.com") == "imap.gmail.com"
    public = email_status(connect=False)
    dumped = str(public)
    assert "app-password" not in dumped
    assert public["configured"] is True
    assert public["user"] == "austin@gmail.com"


def test_unknown_provider_needs_imap_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_AGENT_EMAIL_USER", "austin@company.example")
    monkeypatch.setenv("LOCAL_AGENT_EMAIL_PASSWORD", "secret")
    assert load_email_settings() is None
    status = email_status(connect=False)
    assert status["configured"] is False
    assert "LOCAL_AGENT_EMAIL_IMAP_HOST" in status["message"]


def test_maildir_lists_reads_and_searches_real_messages(maildir_path: Path) -> None:
    listed = list_email(limit=10)
    assert listed["ok"] is True
    assert listed["source"] == "mailbox"
    assert listed["backend"] == "maildir"
    subjects = {item["subject"] for item in listed["items"]}
    assert "Real vendor renewal" in subjects
    assert "Lunch plans" in subjects
    assert all(item["source"] == "mailbox" for item in listed["items"])
    assert all("inbox/" not in str(item.get("path") or "") for item in listed["items"])
    assert all(not str(item.get("uid") or "").endswith(".md") for item in listed["items"])

    uid = next(item["uid"] for item in listed["items"] if item["subject"] == "Real vendor renewal")
    full = read_email(uid)
    assert "configured Maildir" in full["body"]
    assert full["from"] == "finance@real-mailbox.example"

    found = search_email("Thursday")
    assert found["count"] == 1
    assert found["items"][0]["subject"] == "Lunch plans"

    status = email_status(connect=True)
    assert status["connected"] is True
    assert status["message_count"] == 2
    assert maildir_path.is_dir()


def test_maildir_messages_are_not_workspace_samples(
    maildir_path: Path, sample_workspace: Path
) -> None:
    listed = list_email()
    blob = str(listed)
    assert "vendor-renewal" not in blob
    assert "2026-12-22-vendor-renewal.md" not in blob
    workspace_inbox = (sample_workspace / "inbox" / "2026-12-22-vendor-renewal.md").read_text(
        encoding="utf-8"
    )
    assert "design-tool contract" in workspace_inbox
    assert "design-tool contract" not in blob


class _ConfiguredRuntime:
    def openai_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {"name": "email_status", "description": "status", "parameters": {}},
            },
            {
                "type": "function",
                "function": {"name": "list_email", "description": "list", "parameters": {}},
            },
            {
                "type": "function",
                "function": {"name": "triage_inbox", "description": "triage", "parameters": {}},
            },
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        if name == "email_status":
            return json.dumps(
                {
                    "ok": True,
                    "configured": True,
                    "connected": True,
                    "source": "mailbox",
                    "backend": "imap",
                }
            )
        if name == "list_email":
            return json.dumps(
                {
                    "ok": True,
                    "configured": True,
                    "source": "mailbox",
                    "count": 1,
                    "items": [
                        {
                            "uid": "42",
                            "subject": "Board packet",
                            "from": "ceo@real-mailbox.example",
                            "preview": "Please review before Monday",
                            "source": "mailbox",
                        }
                    ],
                }
            )
        if name == "triage_inbox":
            raise AssertionError("email requests must not fall back to workspace inbox notes")
        return '{"ok": false}'


@pytest.mark.asyncio
async def test_mock_email_reads_configured_mailbox_not_workspace() -> None:
    result = await Agent(MockLLM(), _ConfiguredRuntime(), system_prompt="test").run(
        "Connect to my email and read anything important for me to do"
    )
    assert result.status == "completed"
    assert {event["name"] for event in result.tool_events} == {"email_status", "list_email"}
    assert "Board packet" in result.output
    assert "configured mailbox" in result.output.lower()
    assert "Vendor renewal" not in result.output


@pytest.mark.asyncio
async def test_mcp_maildir_tools_return_mailbox_messages(
    maildir_path: Path, sample_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_AGENT_WORKSPACE", str(sample_workspace))
    async with Client(mcp) as client:
        listed = json.loads((await client.call_tool("list_email", {"limit": 5})).content[0].text)
        assert listed["ok"] is True
        assert listed["source"] == "mailbox"
        subjects = {item["subject"] for item in listed["items"]}
        assert "Real vendor renewal" in subjects
        assert "Vendor renewal ping" not in subjects


def test_web_mock_email_with_maildir_uses_mailbox(
    maildir_path: Path, sample_workspace: Path, tmp_path: Path
) -> None:
    settings = load_settings(workspace=sample_workspace, runs_dir=tmp_path / "runs")
    with TestClient(create_app(settings)) as client:
        status = client.get("/api/status").json()
        assert status["email"]["configured"] is True
        assert status["email"]["backend"] == "maildir"
        response = client.post(
            "/api/run",
            json={
                "prompt": "Connect to my email and read anything important for me to do",
                "mock": True,
            },
        )
        payload = response.json()
        assert payload["status"] == "completed"
        assert "Real vendor renewal" in payload["output"]
        assert "Vendor renewal ping" not in payload["output"]
        assert "not configured" not in payload["output"].lower()
        names = {event["name"] for event in payload["tool_events"]}
        assert "list_email" in names
        assert "triage_inbox" not in names


class _FakeIMAP:
    instances: list[_FakeIMAP] = []

    def __init__(self, host: str, port: int, timeout: float | None = None) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self.logged_in = False
        _FakeIMAP.instances.append(self)
        raw = EmailMessage()
        raw["From"] = "alerts@real-mailbox.example"
        raw["To"] = "austin@example.com"
        raw["Subject"] = "IMAP invoice"
        raw["Date"] = "Thu, 24 Dec 2026 08:00:00 +0000"
        raw.set_content("Invoice 19 is due Friday.")
        self._raw = raw.as_bytes()

    def login(self, user: str, password: str) -> tuple[str, list[bytes]]:
        if user != "austin@example.com" or password != "imap-secret":
            raise AssertionError("unexpected IMAP credentials")
        self.logged_in = True
        return "OK", [b"Logged in"]

    def select(self, folder: str, readonly: bool = False) -> tuple[str, list[bytes]]:
        assert folder == "INBOX"
        assert readonly is True
        return "OK", [b"1"]

    def uid(self, command: str, *args: Any) -> tuple[str, list[Any]]:
        if command == "SEARCH":
            criterion = " ".join(str(part) for part in args if part is not None)
            if (
                "TEXT" in criterion
                and "invoice" not in criterion.lower()
                and '"missing"' in criterion
            ):
                return "OK", [b""]
            return "OK", [b"7"]
        if command == "FETCH":
            uid = str(args[0])
            meta = f"{uid} (UID {uid} FLAGS () RFC822 {{{len(self._raw)}}}".encode()
            return "OK", [(meta, self._raw)]
        raise AssertionError(f"unexpected IMAP command {command}")

    def close(self) -> tuple[str, list[bytes]]:
        return "OK", [b"closed"]

    def logout(self) -> tuple[str, list[bytes]]:
        return "BYE", [b"logged out"]

    def starttls(self) -> tuple[str, list[bytes]]:
        return "OK", [b"ready"]


def test_imap_backend_reads_messages_without_leaking_password(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeIMAP.instances.clear()
    monkeypatch.setenv("LOCAL_AGENT_EMAIL_USER", "austin@example.com")
    monkeypatch.setenv("LOCAL_AGENT_EMAIL_PASSWORD", "imap-secret")
    monkeypatch.setenv("LOCAL_AGENT_EMAIL_IMAP_HOST", "imap.example.com")
    monkeypatch.setattr("local_agent.email_mailbox.imaplib.IMAP4_SSL", _FakeIMAP)

    status = email_status(connect=True)
    assert status["connected"] is True
    assert "imap-secret" not in str(status)

    listed = list_email()
    assert listed["items"][0]["subject"] == "IMAP invoice"
    assert listed["items"][0]["source"] == "mailbox"
    full = read_email("7")
    assert "Invoice 19" in full["body"]
    found = search_email("invoice")
    assert found["count"] == 1
    assert _FakeIMAP.instances
    assert all(instance.host == "imap.example.com" for instance in _FakeIMAP.instances)
