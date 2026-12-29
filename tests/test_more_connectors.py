"""Discord, Slack, WhatsApp, Signal, and email-chat connectors."""

from __future__ import annotations

from pathlib import Path

import httpx

from local_agent.connectors.discord import DiscordConnector
from local_agent.connectors.email_chat import EmailChatConnector
from local_agent.connectors.gateway import Gateway
from local_agent.connectors.registry import ConnectorHub
from local_agent.connectors.signal import SignalConnector
from local_agent.connectors.slack import SlackConnector
from local_agent.connectors.whatsapp import WhatsAppConnector
from local_agent.runtime import AgentRuntime


def _runtime(tmp_path: Path) -> AgentRuntime:
    runtime = AgentRuntime(data_dir=tmp_path)
    runtime.runner = lambda prompt, history, preamble: f"echo:{prompt}"
    return runtime


def test_discord_poll_routes_allow_listed_channel(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    gateway = Gateway(runtime)
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/users/@me"):
            return httpx.Response(200, json={"id": "bot"})
        if request.method == "GET" and "/messages" in request.url.path:
            return httpx.Response(
                200,
                json=[{"id": "10", "content": "Remember that discord works", "author": {"id": "u1", "bot": False}}],
            )
        if request.method == "POST":
            sent.append({"path": request.url.path})
            return httpx.Response(200, json={"id": "11"})
        return httpx.Response(404, json={})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    connector = DiscordConnector(token="tok", channel_ids={"chan"}, client=client)
    connector.gateway = gateway
    inbound = connector.poll_once()
    assert inbound and inbound[0].text.startswith("Remember")
    assert runtime.memory.search("discord works")
    assert sent
    connector.stop()
    client.close()


def test_slack_poll_and_unconfigured_idle(tmp_path: Path) -> None:
    idle = SlackConnector(token="", channel_ids=set())
    assert idle.configured is False
    idle.start(Gateway(_runtime(tmp_path)))
    assert idle.status()["running"] is False

    runtime = _runtime(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/conversations.history"):
            return httpx.Response(200, json={"ok": True, "messages": [{"ts": "2.0", "text": "hello slack", "user": "U1"}]})
        return httpx.Response(200, json={"ok": True})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    connector = SlackConnector(token="xoxb", channel_ids={"C1"}, client=client)
    connector.gateway = Gateway(runtime)
    inbound = connector.poll_once()
    assert inbound[0].chat_id == "C1"
    connector.stop()
    client.close()


def test_whatsapp_bridge_and_webhook(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    gateway = Gateway(runtime)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/messages"):
            return httpx.Response(200, json={"messages": [{"from": "1555", "text": "hi whatsapp"}]})
        return httpx.Response(200, json={"ok": True})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    connector = WhatsAppConnector(bridge_url="http://bridge.local", allowed_chats={"1555"}, client=client)
    connector.gateway = gateway
    inbound = connector.poll_once()
    assert inbound[0].text == "hi whatsapp"
    webhook = connector.handle_webhook(
        {"entry": [{"changes": [{"value": {"messages": [{"from": "1555", "text": {"body": "cloud hi"}}]}}]}]}
    )
    assert webhook[0].text == "cloud hi"
    connector.stop()
    client.close()


def test_signal_receive(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        if "/v1/receive/" in request.url.path:
            return httpx.Response(
                200,
                json=[{"envelope": {"source": "+1555", "dataMessage": {"message": "signal ping"}}}],
            )
        return httpx.Response(200, json={})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    connector = SignalConnector(base_url="http://signal.local", number="+1000", allowed_chats={"+1555"}, client=client)
    connector.gateway = Gateway(runtime)
    inbound = connector.poll_once()
    assert inbound[0].text == "signal ping"
    connector.stop()
    client.close()


def test_email_chat_poll_and_reply(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCAL_AGENT_EMAIL_USER", "me@example.com")
    monkeypatch.setenv("LOCAL_AGENT_EMAIL_PASSWORD", "secret")
    monkeypatch.setenv("LOCAL_AGENT_EMAIL_IMAP_HOST", "imap.example.com")
    runtime = _runtime(tmp_path)
    sent: list[str] = []

    class FakeImap:
        def select(self, _folder):
            return "OK", [b"1"]

        def search(self, *_args):
            return "OK", [b"1"]

        def fetch(self, _uid, _spec):
            raw = (
                b"From: Friend <friend@example.com>\r\n"
                b"Subject: Hello\r\n"
                b"\r\n"
                b"Need the atlas summary\r\n"
            )
            return "OK", [(b"1", raw)]

        def logout(self):
            return "OK", []

    class FakeSmtp:
        def __init__(self, *_args, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def starttls(self):
            return None

        def login(self, *_args):
            return None

        def send_message(self, message):
            sent.append(message["To"])

    connector = EmailChatConnector(
        enabled=True,
        allowed_senders={"friend@example.com"},
        imap_factory=lambda _settings: FakeImap(),
        smtp_factory=FakeSmtp,
    )
    connector.gateway = Gateway(runtime)
    inbound = connector.poll_once()
    assert inbound[0].chat_id == "friend@example.com"
    assert sent == ["friend@example.com"]
    connector.stop()


def test_hub_lists_all_connectors(tmp_path: Path) -> None:
    hub = ConnectorHub(Gateway(_runtime(tmp_path)))
    names = {item["name"] for item in hub.statuses()}
    assert names == {"telegram", "discord", "slack", "whatsapp", "signal", "email"}
