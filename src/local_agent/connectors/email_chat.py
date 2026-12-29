"""Email-as-chat connector: IMAP poll inbound, SMTP reply. Separate from mailbox tools."""

from __future__ import annotations

import contextlib
import email
import imaplib
import os
import smtplib
import threading
from email.message import EmailMessage
from typing import Any

from local_agent.connectors.base import GatewayLike, InboundMessage
from local_agent.connectors.common import allowed, env_set, env_text, status_payload
from local_agent.email_mailbox import infer_imap_host, load_email_settings


class EmailChatConnector:
    name = "email"

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        allowed_senders: set[str] | None = None,
        poll_seconds: float = 20.0,
        imap_factory: Any = None,
        smtp_factory: Any = None,
    ) -> None:
        flag = env_text("LOCAL_AGENT_EMAIL_CHAT").lower()
        self.enabled = bool(enabled) if enabled is not None else flag in {"1", "true", "yes", "on"}
        self.allowed_senders = {
            item.lower() for item in (allowed_senders if allowed_senders is not None else env_set("LOCAL_AGENT_EMAIL_CHAT_ALLOWED"))
        }
        self.poll_seconds = poll_seconds
        self.imap_factory = imap_factory
        self.smtp_factory = smtp_factory
        self.gateway: GatewayLike | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_error: str | None = None
        self._seen: set[str] = set()

    @property
    def configured(self) -> bool:
        return self.enabled and load_email_settings() is not None

    def status(self) -> dict[str, Any]:
        detail = "IMAP poll + SMTP reply"
        if not self.enabled:
            detail = "Set LOCAL_AGENT_EMAIL_CHAT=1 to treat mail as a chat surface."
        elif load_email_settings() is None:
            detail = "Connect IMAP or Gmail in Settings before enabling email chat."
        return status_payload(
            self.name,
            configured=self.configured,
            running=bool(self._thread and self._thread.is_alive()),
            allow_list=self.allowed_senders,
            error=self.last_error,
            mode="imap-smtp",
            detail=detail,
        )

    def start(self, gateway: GatewayLike) -> None:
        self.gateway = gateway
        if not self.configured:
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="email-chat-connector", daemon=True)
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
        settings = load_email_settings()
        if settings is None or not settings.user:
            return
        message = EmailMessage()
        message["From"] = settings.user
        message["To"] = chat_id
        message["Subject"] = "Local Agent"
        message.set_content(text[:8000])
        host = env_text("LOCAL_AGENT_SMTP_HOST") or _smtp_host(settings.user, settings.host)
        port = int(env_text("LOCAL_AGENT_SMTP_PORT", "587") or "587")
        factory = self.smtp_factory or smtplib.SMTP
        with factory(host, port, timeout=20) as smtp:
            smtp.starttls()
            if settings.password:
                smtp.login(settings.user, settings.password)
            smtp.send_message(message)

    def poll_once(self) -> list[InboundMessage]:
        if not self.configured:
            return []
        settings = load_email_settings()
        if settings is None:
            return []
        inbound: list[InboundMessage] = []
        client = self._open_imap(settings)
        try:
            client.select(settings.folder or "INBOX")
            status, data = client.search(None, "UNSEEN")
            if status != "OK":
                return []
            ids = (data[0] or b"").split()
            for uid in ids[-10:]:
                key = uid.decode() if isinstance(uid, bytes) else str(uid)
                if key in self._seen:
                    continue
                fetch_status, fetched = client.fetch(uid, "(RFC822)")
                if fetch_status != "OK" or not fetched:
                    continue
                raw = fetched[0][1] if isinstance(fetched[0], tuple) else b""
                parsed = email.message_from_bytes(raw)
                sender = email.utils.parseaddr(parsed.get("From") or "")[1].lower()
                body = _plain_text(parsed).strip()
                self._seen.add(key)
                if not sender or not body:
                    continue
                if self.allowed_senders and not allowed(sender, self.allowed_senders):
                    continue
                message = InboundMessage(connector=self.name, chat_id=sender, text=body[:4000], user_id=sender)
                inbound.append(message)
                if self.gateway is not None:
                    reply = self.gateway.handle(message)
                    self.send(sender, reply.text)
        finally:
            with contextlib.suppress(Exception):
                client.logout()
        return inbound

    def _open_imap(self, settings: Any) -> Any:
        if self.imap_factory is not None:
            return self.imap_factory(settings)
        host = settings.host or infer_imap_host(settings.user or "")
        if not host:
            raise RuntimeError("IMAP host is not configured.")
        client = imaplib.IMAP4_SSL(host, int(settings.port or 993))
        client.login(settings.user, settings.password)
        return client

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.poll_once()
                self.last_error = None
            except Exception as exc:  # noqa: BLE001 - keep polling after transient errors
                self.last_error = str(exc)
            self._stop.wait(self.poll_seconds)


def _plain_text(message: email.message.Message) -> str:
    if message.is_multipart():
        for part in message.walk():
            if part.get_content_type() == "text/plain":
                payload = part.get_payload(decode=True) or b""
                return payload.decode(part.get_content_charset() or "utf-8", errors="replace")
        return ""
    payload = message.get_payload(decode=True) or b""
    if isinstance(payload, bytes):
        return payload.decode(message.get_content_charset() or "utf-8", errors="replace")
    return str(payload)


def _smtp_host(user: str, imap_host: str | None) -> str:
    if imap_host and imap_host.startswith("imap."):
        return "smtp." + imap_host[5:]
    inferred = infer_imap_host(user)
    if inferred and inferred.startswith("imap."):
        return "smtp." + inferred[5:]
    return os.environ.get("LOCAL_AGENT_EMAIL_IMAP_HOST") or "localhost"
