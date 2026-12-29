"""Start and report every optional chat connector."""

from __future__ import annotations

from typing import Any

from local_agent.connectors.discord import DiscordConnector
from local_agent.connectors.email_chat import EmailChatConnector
from local_agent.connectors.gateway import Gateway
from local_agent.connectors.signal import SignalConnector
from local_agent.connectors.slack import SlackConnector
from local_agent.connectors.telegram import TelegramConnector
from local_agent.connectors.whatsapp import WhatsAppConnector


class ConnectorHub:
    def __init__(self, gateway: Gateway) -> None:
        self.gateway = gateway
        self.telegram = TelegramConnector()
        self.discord = DiscordConnector()
        self.slack = SlackConnector()
        self.whatsapp = WhatsAppConnector()
        self.signal = SignalConnector()
        self.email = EmailChatConnector()
        self._all = (
            self.telegram,
            self.discord,
            self.slack,
            self.whatsapp,
            self.signal,
            self.email,
        )

    def start(self) -> None:
        for connector in self._all:
            connector.start(self.gateway)

    def stop(self) -> None:
        for connector in self._all:
            connector.stop()

    def statuses(self) -> list[dict[str, Any]]:
        return [connector.status() for connector in self._all]

    def get(self, name: str) -> Any:
        for connector in self._all:
            if connector.name == name:
                return connector
        return None

    def notify(self, text: str, *, preferred: str | None = None) -> bool:
        order = []
        if preferred:
            chosen = self.get(preferred)
            if chosen is not None:
                order.append(chosen)
        order.extend(connector for connector in self._all if connector not in order)
        for connector in order:
            if not getattr(connector, "configured", False):
                continue
            target = _notify_target(connector)
            if not target:
                continue
            connector.send(target, text[:1500])
            return True
        return False


def _notify_target(connector: Any) -> str | None:
    for attr in ("allowed_chats", "channel_ids", "allowed_senders"):
        values = getattr(connector, attr, None)
        if values:
            return sorted(values)[0]
    return None
