"""Dashboard connector used by the FastAPI chat surface."""

from __future__ import annotations

from local_agent.connectors.base import GatewayLike, InboundMessage


class DashboardConnector:
    name = "dashboard"

    def __init__(self) -> None:
        self.gateway: GatewayLike | None = None

    def start(self, gateway: GatewayLike) -> None:
        self.gateway = gateway

    def stop(self) -> None:
        self.gateway = None

    def send(self, chat_id: str, text: str) -> None:
        return None

    def receive(self, text: str, *, chat_id: str = "ui") -> str:
        if self.gateway is None:
            raise RuntimeError("Dashboard connector is not started.")
        reply = self.gateway.handle(InboundMessage(connector=self.name, chat_id=chat_id, text=text))
        return reply.text
