"""WhatsApp connector via a local bridge or Cloud API webhook payloads."""

from __future__ import annotations

import threading
from typing import Any

import httpx

from local_agent.connectors.base import GatewayLike, InboundMessage
from local_agent.connectors.common import allowed, env_set, env_text, status_payload

GRAPH_ROOT = "https://graph.facebook.com/v21.0"


class WhatsAppConnector:
    name = "whatsapp"

    def __init__(
        self,
        *,
        bridge_url: str | None = None,
        token: str | None = None,
        phone_id: str | None = None,
        allowed_chats: set[str] | None = None,
        client: httpx.Client | None = None,
        poll_seconds: float = 4.0,
    ) -> None:
        self.bridge_url = (bridge_url if bridge_url is not None else env_text("LOCAL_AGENT_WHATSAPP_BRIDGE_URL")).rstrip("/")
        self.token = token if token is not None else env_text("LOCAL_AGENT_WHATSAPP_TOKEN")
        self.phone_id = phone_id if phone_id is not None else env_text("LOCAL_AGENT_WHATSAPP_PHONE_ID")
        self.allowed_chats = allowed_chats if allowed_chats is not None else env_set("LOCAL_AGENT_WHATSAPP_ALLOWED")
        self.client = client
        self.poll_seconds = poll_seconds
        self.gateway: GatewayLike | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_error: str | None = None

    @property
    def configured(self) -> bool:
        return bool(self.bridge_url or (self.token and self.phone_id))

    def status(self) -> dict[str, Any]:
        if self.bridge_url:
            mode = "local-bridge"
            detail = self.bridge_url
        elif self.token and self.phone_id:
            mode = "cloud-api"
            detail = "Inbound messages arrive through /api/connectors/whatsapp/webhook"
        else:
            mode = "bridge-or-cloud"
            detail = "Set LOCAL_AGENT_WHATSAPP_BRIDGE_URL or Cloud API token and phone id."
        return status_payload(
            self.name,
            configured=self.configured,
            running=bool(self._thread and self._thread.is_alive()),
            allow_list=self.allowed_chats,
            error=self.last_error,
            mode=mode,
            detail=detail,
        )

    def start(self, gateway: GatewayLike) -> None:
        self.gateway = gateway
        if not self.bridge_url:
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="whatsapp-connector", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=2.0)
        self._thread = None

    def send(self, chat_id: str, text: str) -> None:
        if self.bridge_url:
            self._request("POST", f"{self.bridge_url}/send", {"to": chat_id, "text": text[:3900]})
            return
        if not (self.token and self.phone_id):
            return
        self._request(
            "POST",
            f"{GRAPH_ROOT}/{self.phone_id}/messages",
            {
                "messaging_product": "whatsapp",
                "to": chat_id,
                "type": "text",
                "text": {"body": text[:3900]},
            },
            headers={"Authorization": f"Bearer {self.token}"},
        )

    def poll_once(self) -> list[InboundMessage]:
        if not self.bridge_url:
            return []
        payload = self._request("GET", f"{self.bridge_url}/messages")
        items = payload.get("messages") if isinstance(payload, dict) else payload
        inbound: list[InboundMessage] = []
        for item in items or []:
            chat_id = str(item.get("from") or item.get("chat_id") or "")
            text = str(item.get("text") or item.get("body") or "").strip()
            if not chat_id or not text or not allowed(chat_id, self.allowed_chats):
                continue
            message = InboundMessage(connector=self.name, chat_id=chat_id, text=text)
            inbound.append(message)
            if self.gateway is not None:
                reply = self.gateway.handle(message)
                self.send(chat_id, reply.text)
        return inbound

    def handle_webhook(self, payload: dict[str, Any]) -> list[InboundMessage]:
        inbound: list[InboundMessage] = []
        for entry in payload.get("entry") or []:
            for change in entry.get("changes") or []:
                value = change.get("value") or {}
                for item in value.get("messages") or []:
                    chat_id = str(item.get("from") or "")
                    text = str((item.get("text") or {}).get("body") or "").strip()
                    if not chat_id or not text or not allowed(chat_id, self.allowed_chats):
                        continue
                    message = InboundMessage(connector=self.name, chat_id=chat_id, text=text)
                    inbound.append(message)
                    if self.gateway is not None:
                        reply = self.gateway.handle(message)
                        self.send(chat_id, reply.text)
        return inbound

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.poll_once()
                self.last_error = None
            except Exception as exc:  # noqa: BLE001 - keep polling after transient errors
                self.last_error = str(exc)
            self._stop.wait(self.poll_seconds)

    def _request(
        self,
        method: str,
        url: str,
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> Any:
        client = self.client or httpx.Client(timeout=20.0)
        close = self.client is None
        try:
            response = client.request(method, url, json=payload, headers=headers)
            response.raise_for_status()
            if not response.content:
                return {}
            return response.json()
        finally:
            if close:
                client.close()
