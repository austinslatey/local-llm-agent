"""Signal connector using a local signal-cli REST daemon."""

from __future__ import annotations

import threading
from typing import Any

import httpx

from local_agent.connectors.base import GatewayLike, InboundMessage
from local_agent.connectors.common import allowed, env_set, env_text, status_payload


class SignalConnector:
    name = "signal"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        number: str | None = None,
        allowed_chats: set[str] | None = None,
        client: httpx.Client | None = None,
        poll_seconds: float = 4.0,
    ) -> None:
        self.base_url = (base_url if base_url is not None else env_text("LOCAL_AGENT_SIGNAL_CLI_URL", "http://127.0.0.1:8080")).rstrip("/")
        self.number = number if number is not None else env_text("LOCAL_AGENT_SIGNAL_NUMBER")
        self.allowed_chats = allowed_chats if allowed_chats is not None else env_set("LOCAL_AGENT_SIGNAL_ALLOWED")
        self.client = client
        self.poll_seconds = poll_seconds
        self.gateway: GatewayLike | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_error: str | None = None

    @property
    def configured(self) -> bool:
        return bool(self.number)

    def status(self) -> dict[str, Any]:
        return status_payload(
            self.name,
            configured=self.configured,
            running=bool(self._thread and self._thread.is_alive()),
            allow_list=self.allowed_chats,
            error=self.last_error,
            mode="signal-cli-rest",
            detail=self.base_url if self.configured else "Set LOCAL_AGENT_SIGNAL_NUMBER and run signal-cli REST.",
        )

    def start(self, gateway: GatewayLike) -> None:
        self.gateway = gateway
        if not self.configured:
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="signal-connector", daemon=True)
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
        self._request(
            "POST",
            "/v2/send",
            {"number": self.number, "recipients": [chat_id], "message": text[:3900]},
        )

    def poll_once(self) -> list[InboundMessage]:
        if not self.configured:
            return []
        payload = self._request("GET", f"/v1/receive/{self.number}")
        items = payload if isinstance(payload, list) else payload.get("messages") or []
        inbound: list[InboundMessage] = []
        for item in items:
            envelope = item.get("envelope") or item
            data = envelope.get("dataMessage") or envelope
            chat_id = str(envelope.get("source") or envelope.get("sourceNumber") or item.get("from") or "")
            text = str(data.get("message") or item.get("text") or "").strip()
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

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        client = self.client or httpx.Client(timeout=20.0)
        close = self.client is None
        try:
            response = client.request(method, f"{self.base_url}{path}", json=payload)
            response.raise_for_status()
            if not response.content:
                return {}
            return response.json()
        finally:
            if close:
                client.close()
