"""Telegram connector using Bot API long polling. Idle when no token is set."""

from __future__ import annotations

import os
import threading
from typing import Any

import httpx

from local_agent.connectors.base import GatewayLike, InboundMessage

API_ROOT = "https://api.telegram.org"


class TelegramConnector:
    name = "telegram"

    def __init__(
        self,
        token: str | None = None,
        *,
        allowed_chats: set[str] | None = None,
        poll_seconds: float = 25.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.token = (token if token is not None else os.environ.get("LOCAL_AGENT_TELEGRAM_TOKEN") or "").strip()
        allowed = allowed_chats
        if allowed is None:
            raw = os.environ.get("LOCAL_AGENT_TELEGRAM_ALLOWED_CHATS") or ""
            allowed = {item.strip() for item in raw.split(",") if item.strip()}
        self.allowed_chats = allowed
        self.poll_seconds = poll_seconds
        self.client = client
        self.gateway: GatewayLike | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._offset = 0
        self.last_error: str | None = None

    @property
    def configured(self) -> bool:
        return bool(self.token)

    def status(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "configured": self.configured,
            "running": bool(self._thread and self._thread.is_alive()),
            "allowed_chats": sorted(self.allowed_chats),
            "error": self.last_error,
            "mode": "long-polling",
        }

    def start(self, gateway: GatewayLike) -> None:
        self.gateway = gateway
        if not self.configured:
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="telegram-connector", daemon=True)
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
        self._api("sendMessage", {"chat_id": chat_id, "text": text[:4000]})

    def poll_once(self) -> list[InboundMessage]:
        """Fetch one batch of updates. Used by tests with a fake HTTP client."""
        if not self.configured:
            return []
        payload = self._api(
            "getUpdates",
            {"timeout": 0, "offset": self._offset, "allowed_updates": ["message"]},
        )
        messages: list[InboundMessage] = []
        for update in payload.get("result") or []:
            update_id = int(update.get("update_id") or 0)
            self._offset = max(self._offset, update_id + 1)
            message = update.get("message") or {}
            chat = message.get("chat") or {}
            chat_id = str(chat.get("id") or "")
            text = str(message.get("text") or "").strip()
            if not chat_id or not text:
                continue
            if self.allowed_chats and chat_id not in self.allowed_chats:
                continue
            inbound = InboundMessage(
                connector=self.name,
                chat_id=chat_id,
                text=text,
                user_id=str((message.get("from") or {}).get("id") or "") or None,
            )
            messages.append(inbound)
            if self.gateway is not None:
                reply = self.gateway.handle(inbound)
                self.send(chat_id, reply.text)
        return messages

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                payload = self._api(
                    "getUpdates",
                    {
                        "timeout": int(self.poll_seconds),
                        "offset": self._offset,
                        "allowed_updates": ["message"],
                    },
                )
                self.last_error = None
                for update in payload.get("result") or []:
                    update_id = int(update.get("update_id") or 0)
                    self._offset = max(self._offset, update_id + 1)
                    message = update.get("message") or {}
                    chat = message.get("chat") or {}
                    chat_id = str(chat.get("id") or "")
                    text = str(message.get("text") or "").strip()
                    if not chat_id or not text or self.gateway is None:
                        continue
                    if self.allowed_chats and chat_id not in self.allowed_chats:
                        continue
                    reply = self.gateway.handle(
                        InboundMessage(connector=self.name, chat_id=chat_id, text=text)
                    )
                    self.send(chat_id, reply.text)
            except Exception as exc:  # noqa: BLE001 - keep polling after transient errors
                self.last_error = str(exc)
                self._stop.wait(3.0)

    def _api(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{API_ROOT}/bot{self.token}/{method}"
        client = self.client or httpx.Client(timeout=self.poll_seconds + 10)
        close = self.client is None
        try:
            response = client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
        finally:
            if close:
                client.close()
        if not data.get("ok", True) and "result" not in data:
            raise RuntimeError(data.get("description") or f"Telegram {method} failed")
        return data
