"""Surface connectors that share one agent identity and memory."""

from local_agent.connectors.base import Connector, InboundMessage, OutboundMessage
from local_agent.connectors.cli import CliConnector
from local_agent.connectors.dashboard import DashboardConnector
from local_agent.connectors.gateway import Gateway
from local_agent.connectors.telegram import TelegramConnector

__all__ = [
    "CliConnector",
    "Connector",
    "DashboardConnector",
    "Gateway",
    "InboundMessage",
    "OutboundMessage",
    "TelegramConnector",
]
