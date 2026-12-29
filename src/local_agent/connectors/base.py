"""Connector protocol for multi-surface presence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(slots=True)
class InboundMessage:
    connector: str
    chat_id: str
    text: str
    user_id: str | None = None


@dataclass(slots=True)
class OutboundMessage:
    connector: str
    chat_id: str
    text: str


class Connector(Protocol):
    name: str

    def start(self, gateway: GatewayLike) -> None: ...

    def stop(self) -> None: ...

    def send(self, chat_id: str, text: str) -> None: ...


class GatewayLike(Protocol):
    def handle(self, message: InboundMessage) -> OutboundMessage: ...
