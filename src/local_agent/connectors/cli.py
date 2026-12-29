"""CLI connector: same identity and memory as every other surface."""

from __future__ import annotations

from local_agent.connectors.base import GatewayLike, InboundMessage


class CliConnector:
    name = "cli"

    def __init__(self) -> None:
        self.gateway: GatewayLike | None = None
        self.sent: list[tuple[str, str]] = []

    def start(self, gateway: GatewayLike) -> None:
        self.gateway = gateway

    def stop(self) -> None:
        self.gateway = None

    def send(self, chat_id: str, text: str) -> None:
        self.sent.append((chat_id, text))

    def receive(self, text: str, *, chat_id: str = "local") -> str:
        if self.gateway is None:
            raise RuntimeError("CLI connector is not started.")
        reply = self.gateway.handle(InboundMessage(connector=self.name, chat_id=chat_id, text=text))
        self.send(chat_id, reply.text)
        return reply.text
