"""Discord connector using REST channel polling. Idle without a bot token."""

from __future__ import annotations

import threading
from typing import Any

import httpx

from local_agent.connectors.base import GatewayLike, InboundMessage
from local_agent.connectors.common import allowed, env_set, env_text, status_payload

API_ROOT = "https://discord.com/api/v10"


class DiscordConnector:
    name = "discord"

    def __init__(
        self,
        token: str | None = None,
        *,
        channel_ids: set[str] | None = None,
        client: httpx.Client | None = None,
        poll_seconds: float = 4.0,
    ) -> None:
        self.token = token if token is not None else env_text("LOCAL_AGENT_DISCORD_TOKEN")
        self.channel_ids = channel_ids if channel_ids is not None else env_set("LOCAL_AGENT_DISCORD_CHANNEL_IDS")
        self.client = client
        self.poll_seconds = poll_seconds
        self.gateway: GatewayLike | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._seen: dict[str, str] = {}
        self.last_error: str | None = None
        self._bot_id: str | None = None

    @property
    def configured(self) -> bool:
        return bool(self.token and self.channel_ids)

    def status(self) -> dict[str, Any]:
        detail = "REST channel polling"
        if self.token and not self.channel_ids:
            detail = "Set LOCAL_AGENT_DISCORD_CHANNEL_IDS to an allow-listed channel."
        return status_payload(
            self.name,
            configured=self.configured,
            running=bool(self._thread and self._thread.is_alive()),
            allow_list=self.channel_ids,
            error=self.last_error,
            mode="rest-polling",
            detail=detail,
        )

    def start(self, gateway: GatewayLike) -> None:
        self.gateway = gateway
        if not self.configured:
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="discord-connector", daemon=True)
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
        self._api("POST", f"/channels/{chat_id}/messages", {"content": text[:1900]})

    def poll_once(self) -> list[InboundMessage]:
        if not self.configured:
            return []
        inbound: list[InboundMessage] = []
        if self._bot_id is None:
            me = self._api("GET", "/users/@me")
            self._bot_id = str(me.get("id") or "")
        for channel_id in sorted(self.channel_ids):
            if not allowed(channel_id, self.channel_ids):
                continue
            messages = self._api("GET", f"/channels/{channel_id}/messages?limit=10")
            if not isinstance(messages, list):
                continue
            newest = self._seen.get(channel_id)
            fresh: list[dict[str, Any]] = []
            for item in messages:
                message_id = str(item.get("id") or "")
                if newest and message_id <= newest:
                    continue
                author = item.get("author") or {}
                if author.get("bot") or str(author.get("id") or "") == self._bot_id:
                    continue
                text = str(item.get("content") or "").strip()
                if not text:
                    continue
                fresh.append(item)
            if messages:
                self._seen[channel_id] = str(messages[0].get("id") or newest or "")
            for item in reversed(fresh):
                message = InboundMessage(
                    connector=self.name,
                    chat_id=channel_id,
                    text=str(item.get("content") or "").strip(),
                    user_id=str((item.get("author") or {}).get("id") or "") or None,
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

    def _api(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        url = f"{API_ROOT}{path}"
        headers = {"Authorization": f"Bot {self.token}"}
        client = self.client or httpx.Client(timeout=20.0)
        close = self.client is None
        try:
            response = client.request(method, url, headers=headers, json=payload)
            response.raise_for_status()
            if not response.content:
                return {}
            return response.json()
        finally:
            if close:
                client.close()
