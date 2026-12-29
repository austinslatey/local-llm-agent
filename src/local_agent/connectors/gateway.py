"""Gateway that routes every surface through one runtime."""

from __future__ import annotations

from local_agent.connectors.base import InboundMessage, OutboundMessage
from local_agent.runtime import AgentRuntime


class Gateway:
    def __init__(self, runtime: AgentRuntime) -> None:
        self.runtime = runtime

    def handle(self, message: InboundMessage) -> OutboundMessage:
        result = self.runtime.handle_text(
            message.text,
            connector=message.connector,
            chat_id=message.chat_id,
        )
        return OutboundMessage(connector=message.connector, chat_id=message.chat_id, text=result.output)
