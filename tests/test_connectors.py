"""Shared memory across CLI and dashboard connectors, plus Telegram polling."""

from __future__ import annotations

from pathlib import Path

import httpx

from local_agent.connectors.cli import CliConnector
from local_agent.connectors.dashboard import DashboardConnector
from local_agent.connectors.gateway import Gateway
from local_agent.connectors.telegram import TelegramConnector
from local_agent.runtime import AgentRuntime


def test_memory_written_on_cli_is_recalled_on_dashboard(tmp_path: Path) -> None:
    runtime = AgentRuntime(data_dir=tmp_path)

    def runner(prompt: str, history: list[dict[str, str]], preamble: str) -> str:
        return preamble or prompt

    runtime.runner = runner
    gateway = Gateway(runtime)
    cli = CliConnector()
    dashboard = DashboardConnector()
    cli.start(gateway)
    dashboard.start(gateway)

    ack = cli.receive("Remember that the project codename is Atlas")
    assert "Atlas" in ack

    recalled = dashboard.receive("What is the project codename?")
    assert "Atlas" in recalled
    shared = runtime.memory.search("Atlas")
    assert shared


def test_telegram_poll_once_routes_through_gateway(tmp_path: Path) -> None:
    runtime = AgentRuntime(data_dir=tmp_path)
    runtime.runner = lambda prompt, history, preamble: f"echo:{prompt}"
    gateway = Gateway(runtime)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/getUpdates"):
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "result": [
                        {
                            "update_id": 7,
                            "message": {"chat": {"id": 42}, "text": "Remember that tea is at 4", "from": {"id": 9}},
                        }
                    ],
                },
            )
        if request.url.path.endswith("/sendMessage"):
            return httpx.Response(200, json={"ok": True, "result": {}})
        return httpx.Response(404, json={"ok": False})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    connector = TelegramConnector(token="test-token", allowed_chats={"42"}, client=client)
    connector.start(gateway)
    inbound = connector.poll_once()
    assert inbound
    assert inbound[0].chat_id == "42"
    assert runtime.memory.search("tea")
    connector.stop()
    client.close()


def test_telegram_without_token_stays_idle(tmp_path: Path) -> None:
    connector = TelegramConnector(token="")
    assert connector.configured is False
    connector.start(Gateway(AgentRuntime(data_dir=tmp_path)))
    assert connector.status()["running"] is False
    connector.stop()
