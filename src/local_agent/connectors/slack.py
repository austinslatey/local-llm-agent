"""Slack connector using conversations.history polling. Idle without a bot token."""

from __future__ import annotations

import threading
from typing import Any

import httpx

from local_agent.connectors.base import GatewayLike, InboundMessage
from local_agent.connectors.common import env_set, env_text, status_payload

API_ROOT = "https://slack.com/api"


class SlackConnector:
    name = "slack"

    def __init__(
        self,
        token: str | None = None,
        *,
        channel_ids: set[str] | None = None,
        client: httpx.Client | None = None,
        poll_seconds: float = 4.0,
    ) -> None:
        self.token = token if token is not None else env_text("LOCAL_AGENT_SLACK_BOT_TOKEN")
        self.channel_ids = channel_ids if channel_ids is not None else env_set("LOCAL_AGENT_SLACK_CHANNEL_IDS")
        self.client = client
        self.poll_seconds = poll_seconds
        self.gateway: GatewayLike | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest: dict[str, str] = {}
        self.last_error: str | None = None

    @property
    def configured(self) -> bool:
        return bool(self.token and self.channel_ids)

    def status(self) -> dict[str, Any]:
        detail = "conversations.history polling"
        if self.token and not self.channel_ids:
            detail = "Set LOCAL_AGENT_SLACK_CHANNEL_IDS to an allow-listed channel."
        return status_payload(
            self.name,
            configured=self.configured,
            running=bool(self._thread and self._thread.is_alive()),
            allow_list=self.channel_ids,
            error=self.last_error,
            mode="history-polling",
            detail=detail,
        )

    def start(self, gateway: GatewayLike) -> None:
        self.gateway = gateway
        if not self.configured:
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="slack-connector", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=2.0)
        self._thread = None

    def send(self, chat_id: str, text: str) -> None:
        if not self.configured:
            return
        self._api("chat.postMessage", {"channel": chat_id, "text": text[:3900]})

    def poll_once(self) -> list[InboundMessage]:
        if not self.configured:
            return []
        inbound: list[InboundMessage] = []
        for channel_id in sorted(self.channel_ids):
            payload = self._api(
                "conversations.history",
                {"channel": channel_id, "limit": 10, "oldest": self._latest.get(channel_id) or "0"},
            )
            messages = list(payload.get("messages") or [])
            newest = self._latest.get(channel_id) or "0"
            fresh: list[dict[str, Any]] = []
            for item in messages:
                ts = str(item.get("ts") or "0")
                if ts <= newest:
                    continue
                if item.get("bot_id") or item.get("subtype"):
                    continue
                text = str(item.get("text") or "").strip()
                if not text:
                    continue
                fresh.append(item)
                if ts > newest:
                    newest = ts
            self._latest[channel_id] = newest
            for item in reversed(fresh):
                message = InboundMessage(
                    connector=self.name,
                    chat_id=channel_id,
                    text=str(item.get("text") or "").strip(),
                    user_id=str(item.get("user") or "") or None,
                )
                inbound.append(message)
                if self.gateway is not None:
                    reply = self.gateway.handle(message)
                    self.send(channel_id, reply.text)
        return inbound

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.poll_once()
                self.last_error = None
            except Exception as exc:  # noqa: BLE001 - keep polling after transient errors
                self.last_error = str(exc)
            self._stop.wait(self.poll_seconds)

    def _api(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self.token}"}
        client = self.client or httpx.Client(timeout=20.0)
        close = self.client is None
        try:
            response = client.post(f"{API_ROOT}/{method}", headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
        finally:
            if close:
                client.close()
        if not data.get("ok", False):
            raise RuntimeError(data.get("error") or f"Slack {method} failed")
        return data
