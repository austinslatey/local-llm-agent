"""Read a real mailbox over IMAP, or a local Maildir, when configured.

Credentials come only from the environment or `.env`. This module never
invents a mailbox and never treats workspace sample files as email.
"""

from __future__ import annotations

import contextlib
import email
import imaplib
import json
import mailbox
import os
import re
from dataclasses import dataclass
from email.header import decode_header, make_header
from email.message import Message
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

from local_agent.config import load_env, user_data_dir
from local_agent.gmail_oauth import (
    GmailOAuthError,
    gmail_connected,
    gmail_profile_count,
    google_status,
    list_gmail,
    read_gmail,
    search_gmail,
)

MAX_LIST = 25
DEFAULT_LIST = 10
MAX_BODY_CHARS = 20_000
IMAP_TIMEOUT_SECONDS = 20.0

SETUP_HINT = (
    "Email is not configured. No email account is connected. Open Settings → Email & Accounts "
    "and Sign in with Google (Gmail) or connect Other Email (IMAP). "
    "Workspace inbox/*.md notes are not a mailbox."
)

_PROVIDER_HOSTS = {
    "gmail.com": "imap.gmail.com",
    "googlemail.com": "imap.gmail.com",
    "outlook.com": "outlook.office365.com",
    "hotmail.com": "outlook.office365.com",
    "live.com": "outlook.office365.com",
    "office365.com": "outlook.office365.com",
    "yahoo.com": "imap.mail.yahoo.com",
    "icloud.com": "imap.mail.me.com",
    "me.com": "imap.mail.me.com",
    "mac.com": "imap.mail.me.com",
}


class MailboxError(ValueError):
    """Raised when mailbox configuration or a mailbox operation fails."""


@dataclass(frozen=True, slots=True)
class EmailSettings:
    backend: str
    user: str
    password: str
    host: str
    port: int
    folder: str
    use_ssl: bool
    maildir: Path | None

    def public_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "backend": self.backend,
            "folder": self.folder,
        }
        if self.backend == "imap":
            payload["host"] = self.host
            payload["port"] = self.port
            payload["user"] = self.user
            payload["ssl"] = self.use_ssl
        if self.backend == "maildir" and self.maildir is not None:
            payload["maildir"] = str(self.maildir)
        return payload


def _truthy(value: str | None, default: bool) -> bool:
    if value is None or not str(value).strip():
        return default
    return str(value).strip().lower() not in {"0", "false", "no", "off"}


def infer_imap_host(user: str) -> str | None:
    if "@" not in user:
        return None
    domain = user.rsplit("@", 1)[-1].strip().lower()
    return _PROVIDER_HOSTS.get(domain)


def imap_account_path() -> Path:
    return user_data_dir() / "imap_account.json"


def _saved_imap_account() -> dict[str, Any]:
    path = imap_account_path()
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def save_imap_account(
    *,
    user: str,
    password: str,
    host: str | None = None,
    port: int | None = None,
    folder: str | None = None,
    use_ssl: bool = True,
) -> dict[str, Any]:
    cleaned_user = (user or "").strip()
    if not cleaned_user or not password:
        raise MailboxError("IMAP email and password are required.")
    resolved_host = (host or "").strip() or infer_imap_host(cleaned_user) or ""
    if not resolved_host:
        raise MailboxError("IMAP host is required for this email address.")
    payload = {
        "user": cleaned_user,
        "password": password,
        "host": resolved_host,
        "port": int(port or (993 if use_ssl else 143)),
        "folder": (folder or "INBOX").strip() or "INBOX",
        "ssl": bool(use_ssl),
    }
    path = imap_account_path()
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if os.name != "nt":
        os.chmod(path, 0o600)
    return {key: value for key, value in payload.items() if key != "password"}


def disconnect_imap_account() -> None:
    path = imap_account_path()
    if path.is_file():
        path.unlink()


def load_email_settings() -> EmailSettings | None:
    """Return mailbox settings when a real account is configured, else None."""
    load_env()
    saved = _saved_imap_account()
    maildir_raw = (os.getenv("LOCAL_AGENT_EMAIL_MAILDIR") or "").strip()
    user = (os.getenv("LOCAL_AGENT_EMAIL_USER") or saved.get("user") or "").strip()
    password = os.getenv("LOCAL_AGENT_EMAIL_PASSWORD") or str(saved.get("password") or "")
    host = (os.getenv("LOCAL_AGENT_EMAIL_IMAP_HOST") or saved.get("host") or "").strip()
    folder = (
        os.getenv("LOCAL_AGENT_EMAIL_FOLDER") or saved.get("folder") or "INBOX"
    ).strip() or "INBOX"
    port_raw = (os.getenv("LOCAL_AGENT_EMAIL_IMAP_PORT") or str(saved.get("port") or "")).strip()
    ssl_env = os.getenv("LOCAL_AGENT_EMAIL_IMAP_SSL")
    if ssl_env is None and "ssl" in saved:
        use_ssl = bool(saved.get("ssl"))
    else:
        use_ssl = _truthy(ssl_env, True)

    if user and password:
        resolved_host = host or infer_imap_host(user) or ""
        if not resolved_host:
            return None
        try:
            port = int(port_raw) if port_raw else (993 if use_ssl else 143)
        except ValueError as exc:
            raise MailboxError("LOCAL_AGENT_EMAIL_IMAP_PORT must be an integer.") from exc
        return EmailSettings(
            backend="imap",
            user=user,
            password=password,
            host=resolved_host,
            port=port,
            folder=folder,
            use_ssl=use_ssl,
            maildir=None,
        )

    if maildir_raw:
        path = Path(maildir_raw).expanduser()
        return EmailSettings(
            backend="maildir",
            user="",
            password="",
            host="",
            port=0,
            folder=folder,
            use_ssl=False,
            maildir=path,
        )
    return None


def email_configured() -> bool:
    if gmail_connected():
        return True
    try:
        return load_email_settings() is not None
    except MailboxError:
        return False


def email_status(*, connect: bool = False) -> dict[str, Any]:
    """Describe mailbox configuration. Never includes the password."""
    google = google_status()
    if google.get("connected"):
        payload: dict[str, Any] = {
            "ok": True,
            "configured": True,
            "connected": False,
            "source": "mailbox",
            "backend": "gmail",
            "user": google.get("email"),
            "folder": "INBOX",
            "google": google,
            "message": google.get("message") or "Gmail is connected.",
        }
        if not connect:
            payload["connected"] = True
            return payload
        try:
            payload["connected"] = True
            payload["message_count"] = gmail_profile_count()
            payload["message"] = f"Connected to Gmail as {google.get('email') or 'your account'}."
            return payload
        except Exception as exc:  # noqa: BLE001 - status should stay structured
            payload["ok"] = False
            payload["connected"] = False
            payload["error"] = type(exc).__name__
            payload["message"] = str(exc)
            return payload
    try:
        settings = load_email_settings()
    except MailboxError as exc:
        return {
            "ok": False,
            "configured": False,
            "connected": False,
            "source": "mailbox",
            "error": type(exc).__name__,
            "message": str(exc),
        }
    if settings is None:
        missing_host = bool(
            (os.getenv("LOCAL_AGENT_EMAIL_USER") or "").strip()
            and (os.getenv("LOCAL_AGENT_EMAIL_PASSWORD") or "")
            and not (os.getenv("LOCAL_AGENT_EMAIL_IMAP_HOST") or "").strip()
            and infer_imap_host(os.getenv("LOCAL_AGENT_EMAIL_USER") or "") is None
        )
        message = SETUP_HINT
        if missing_host:
            message = (
                "Email user and password are set, but LOCAL_AGENT_EMAIL_IMAP_HOST "
                "is missing and the address is not a known provider. " + SETUP_HINT
            )
        return {
            "ok": True,
            "configured": False,
            "connected": False,
            "source": "mailbox",
            "google": google,
            "message": message,
        }

    payload: dict[str, Any] = {
        "ok": True,
        "configured": True,
        "connected": False,
        "source": "mailbox",
        **settings.public_dict(),
        "google": google,
        "message": "Mailbox is configured.",
    }
    if not connect:
        return payload
    try:
        probe = _open_mailbox(settings)
        try:
            count = probe.count()
        finally:
            probe.close()
        payload["connected"] = True
        payload["message_count"] = count
        payload["message"] = f"Connected to the {settings.backend} mailbox."
        return payload
    except Exception as exc:  # noqa: BLE001 - status should stay structured
        payload["ok"] = False
        payload["connected"] = False
        payload["error"] = type(exc).__name__
        payload["message"] = _safe_error(exc, settings)
        return payload


def list_email(*, limit: int = DEFAULT_LIST, unread_only: bool = False) -> dict[str, Any]:
    if gmail_connected():
        try:
            return list_gmail(limit=limit, unread_only=unread_only)
        except GmailOAuthError as exc:
            raise MailboxError(str(exc)) from exc
    settings = _require_settings()
    capped = max(1, min(int(limit or DEFAULT_LIST), MAX_LIST))
    box = _open_mailbox(settings)
    try:
        items = box.list_messages(limit=capped, unread_only=unread_only)
    finally:
        box.close()
    return {
        "ok": True,
        "configured": True,
        "source": "mailbox",
        "backend": settings.backend,
        "folder": settings.folder,
        "count": len(items),
        "items": items,
        "message": (
            "Mailbox is empty."
            if not items
            else f"{len(items)} message(s) from the configured mailbox."
        ),
    }


def search_email(query: str, *, limit: int = DEFAULT_LIST) -> dict[str, Any]:
    needle = (query or "").strip()
    if not needle:
        raise MailboxError("search_email requires a non-empty query.")
    if gmail_connected():
        try:
            return search_gmail(needle, limit=limit)
        except GmailOAuthError as exc:
            raise MailboxError(str(exc)) from exc
    settings = _require_settings()
    capped = max(1, min(int(limit or DEFAULT_LIST), MAX_LIST))
    box = _open_mailbox(settings)
    try:
        items = box.search_messages(needle, limit=capped)
    finally:
        box.close()
    return {
        "ok": True,
        "configured": True,
        "source": "mailbox",
        "backend": settings.backend,
        "query": needle,
        "count": len(items),
        "items": items,
        "message": (
            f"No mailbox messages match {needle!r}."
            if not items
            else f"{len(items)} mailbox message(s) match {needle!r}."
        ),
    }


def read_email(uid: str) -> dict[str, Any]:
    message_id = str(uid or "").strip()
    if not message_id:
        raise MailboxError("read_email requires a message uid.")
    if gmail_connected():
        try:
            return read_gmail(message_id)
        except GmailOAuthError as exc:
            raise MailboxError(str(exc)) from exc
    settings = _require_settings()
    box = _open_mailbox(settings)
    try:
        item = box.read_message(message_id)
    finally:
        box.close()
    return {
        "ok": True,
        "configured": True,
        "source": "mailbox",
        "backend": settings.backend,
        **item,
    }


def unconfigured_result() -> dict[str, Any]:
    status = email_status(connect=False)
    status["ok"] = False
    status["configured"] = False
    status["items"] = []
    status["count"] = 0
    status["message"] = status.get("message") or SETUP_HINT
    return status


def live_mailbox_mode() -> bool:
    return (os.getenv("LOCAL_AGENT_LIVE_MAILBOX") or "").strip().lower() in {"1", "true", "yes", "on"}


def triage_mailbox(*, limit: int = DEFAULT_LIST) -> dict[str, Any]:
    """Triage a live mailbox, or tell the user to connect Gmail/IMAP."""
    if email_configured():
        listed = list_email(limit=limit, unread_only=False)
        items = []
        for row in listed.get("items") or []:
            items.append(
                {
                    "uid": row.get("uid"),
                    "title": row.get("subject") or "(no subject)",
                    "from": row.get("from"),
                    "date": row.get("date"),
                    "preview": row.get("preview") or row.get("snippet") or "",
                    "unread": row.get("unread"),
                    "source": "mailbox",
                }
            )
        return {
            "ok": True,
            "configured": True,
            "source": "mailbox",
            "backend": listed.get("backend"),
            "count": len(items),
            "items": items,
            "message": listed.get("message") or f"{len(items)} mailbox message(s) ready for triage.",
        }
    if live_mailbox_mode():
        payload = unconfigured_result()
        payload["message"] = SETUP_HINT
        return payload
    return {}


def _require_settings() -> EmailSettings:
    settings = load_email_settings()
    if settings is None:
        raise MailboxError(SETUP_HINT)
    return settings


def _safe_error(exc: Exception, settings: EmailSettings | None) -> str:
    text = str(exc) or type(exc).__name__
    if settings and settings.password:
        text = text.replace(settings.password, "***")
    return text


def _open_mailbox(settings: EmailSettings) -> _Mailbox:
    if settings.backend == "maildir":
        if settings.maildir is None:
            raise MailboxError("LOCAL_AGENT_EMAIL_MAILDIR is not set.")
        return MaildirMailbox(settings.maildir)
    return ImapMailbox(settings)


def _decode_header_value(value: str | None) -> str:
    if not value:
        return ""
    try:
        return str(make_header(decode_header(value)))
    except Exception:  # noqa: BLE001 - keep the raw header if decoding fails
        return value


def _message_date(message: Message) -> str:
    raw = message.get("Date")
    if not raw:
        return ""
    try:
        parsed = parsedate_to_datetime(raw)
    except (TypeError, ValueError, IndexError):
        return raw
    if parsed is None:
        return raw
    return parsed.isoformat()


def _plain_body(message: Message) -> str:
    if message.is_multipart():
        html_fallback = ""
        for part in message.walk():
            if part.get_content_maintype() == "multipart":
                continue
            disposition = str(part.get("Content-Disposition") or "").lower()
            if "attachment" in disposition:
                continue
            payload = _decode_part(part)
            if part.get_content_type() == "text/plain" and payload:
                return payload
            if part.get_content_type() == "text/html" and payload and not html_fallback:
                html_fallback = _strip_html(payload)
        return html_fallback
    payload = _decode_part(message)
    if message.get_content_type() == "text/html":
        return _strip_html(payload)
    return payload


def _decode_part(part: Message) -> str:
    raw = part.get_payload(decode=True)
    if raw is None:
        payload = part.get_payload()
        return payload if isinstance(payload, str) else ""
    charset = part.get_content_charset() or "utf-8"
    try:
        return raw.decode(charset, errors="replace")
    except LookupError:
        return raw.decode("utf-8", errors="replace")


def _strip_html(text: str) -> str:
    cleaned = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", text)
    cleaned = re.sub(r"(?s)<[^>]+>", " ", cleaned)
    return " ".join(cleaned.split())


def _preview(text: str, limit: int = 280) -> str:
    collapsed = " ".join((text or "").split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3] + "..."


def _clip_body(text: str) -> str:
    if len(text) <= MAX_BODY_CHARS:
        return text
    return text[: MAX_BODY_CHARS - 3] + "..."


def summarize_message(uid: str, message: Message, *, unread: bool | None = None) -> dict[str, Any]:
    body = _plain_body(message)
    item: dict[str, Any] = {
        "uid": str(uid),
        "from": _decode_header_value(message.get("From")),
        "to": _decode_header_value(message.get("To")),
        "subject": _decode_header_value(message.get("Subject")) or "(no subject)",
        "date": _message_date(message),
        "preview": _preview(body),
        "source": "mailbox",
    }
    if unread is not None:
        item["unread"] = unread
    return item


def full_message(uid: str, message: Message, *, unread: bool | None = None) -> dict[str, Any]:
    item = summarize_message(uid, message, unread=unread)
    item["body"] = _clip_body(_plain_body(message))
    item["message_id"] = message.get("Message-ID") or ""
    return item


class _Mailbox:
    def count(self) -> int:
        raise NotImplementedError

    def list_messages(self, *, limit: int, unread_only: bool) -> list[dict[str, Any]]:
        raise NotImplementedError

    def search_messages(self, query: str, *, limit: int) -> list[dict[str, Any]]:
        raise NotImplementedError

    def read_message(self, uid: str) -> dict[str, Any]:
        raise NotImplementedError

    def close(self) -> None:
        return None


class MaildirMailbox(_Mailbox):
    def __init__(self, path: Path) -> None:
        resolved = path.expanduser().resolve()
        if not resolved.exists():
            raise MailboxError(f"Maildir {resolved} does not exist.")
        self.path = resolved
        self._box = mailbox.Maildir(str(resolved), create=False)

    def _unread_keys(self) -> set[str]:
        new_dir = self.path / "new"
        if not new_dir.is_dir():
            return set()
        return {path.name.split(":")[0] for path in new_dir.iterdir() if path.is_file()}

    def _iter_messages(self) -> list[tuple[str, Message, bool]]:
        unread_keys = self._unread_keys()
        rows: list[tuple[str, Message, bool]] = []
        for key in self._box.iterkeys():
            message = self._box.get_message(key)
            unread = str(key) in unread_keys
            rows.append((str(key), message, unread))
        rows.sort(key=lambda row: _message_date(row[1]), reverse=True)
        return rows

    def count(self) -> int:
        return len(list(self._box.iterkeys()))

    def list_messages(self, *, limit: int, unread_only: bool) -> list[dict[str, Any]]:
        items = []
        for uid, message, unread in self._iter_messages():
            if unread_only and not unread:
                continue
            items.append(summarize_message(uid, message, unread=unread))
            if len(items) >= limit:
                break
        return items

    def search_messages(self, query: str, *, limit: int) -> list[dict[str, Any]]:
        needle = query.lower()
        items = []
        for uid, message, unread in self._iter_messages():
            blob = " ".join(
                [
                    _decode_header_value(message.get("From")),
                    _decode_header_value(message.get("To")),
                    _decode_header_value(message.get("Subject")),
                    _plain_body(message),
                ]
            ).lower()
            if needle not in blob:
                continue
            items.append(summarize_message(uid, message, unread=unread))
            if len(items) >= limit:
                break
        return items

    def read_message(self, uid: str) -> dict[str, Any]:
        try:
            message = self._box.get_message(uid)
        except KeyError as exc:
            raise MailboxError(f"No mailbox message with uid {uid!r}.") from exc
        unread = uid in self._unread_keys()
        return full_message(uid, message, unread=unread)

    def close(self) -> None:
        self._box.close()


class ImapMailbox(_Mailbox):
    def __init__(self, settings: EmailSettings) -> None:
        self.settings = settings
        self._imap = _imap_connect(settings)
        try:
            status, _ = self._imap.login(settings.user, settings.password)
            if status != "OK":
                raise MailboxError("IMAP login failed.")
            status, _ = self._imap.select(settings.folder, readonly=True)
            if status != "OK":
                raise MailboxError(f"Could not open mailbox folder {settings.folder!r}.")
        except Exception:
            self.close()
            raise

    def count(self) -> int:
        status, data = self._imap.uid("SEARCH", None, "ALL")
        if status != "OK":
            raise MailboxError("IMAP search failed.")
        return len(_uid_list(data))

    def list_messages(self, *, limit: int, unread_only: bool) -> list[dict[str, Any]]:
        criterion = "UNSEEN" if unread_only else "ALL"
        uids = self._search_uids(criterion)
        return self._fetch_summaries(uids[-limit:][::-1])

    def search_messages(self, query: str, *, limit: int) -> list[dict[str, Any]]:
        quoted = _imap_quote(query)
        uids = self._search_uids("TEXT", quoted)
        if not uids:
            uids = self._search_uids("SUBJECT", quoted)
        return self._fetch_summaries(uids[-limit:][::-1])

    def read_message(self, uid: str) -> dict[str, Any]:
        status, data = self._imap.uid("FETCH", uid, "(RFC822 FLAGS)")
        if status != "OK":
            raise MailboxError(f"Could not fetch mailbox message {uid!r}.")
        raw, flags = _rfc822_from_fetch(data)
        if raw is None:
            raise MailboxError(f"No mailbox message with uid {uid!r}.")
        message = email.message_from_bytes(raw)
        unread = b"\\Seen" not in flags and "\\Seen" not in flags.decode("utf-8", "replace")
        return full_message(uid, message, unread=unread)

    def close(self) -> None:
        imap = getattr(self, "_imap", None)
        if imap is None:
            return
        with contextlib.suppress(Exception):
            imap.close()
        with contextlib.suppress(Exception):
            imap.logout()
        self._imap = None

    def _search_uids(self, *criteria: str) -> list[str]:
        status, data = self._imap.uid("SEARCH", None, *criteria)
        if status != "OK":
            raise MailboxError("IMAP search failed.")
        return _uid_list(data)

    def _fetch_summaries(self, uids: list[str]) -> list[dict[str, Any]]:
        items = []
        for uid in uids:
            status, data = self._imap.uid("FETCH", uid, "(RFC822.HEADER FLAGS BODY.PEEK[TEXT])")
            if status != "OK":
                continue
            raw, flags = _rfc822_from_fetch(data)
            if raw is None:
                # Some servers return HEADER and TEXT as separate parts; rebuild a stub.
                header_bytes, text_bytes, flags = _header_and_text(data)
                if header_bytes is None:
                    continue
                raw = header_bytes + b"\r\n" + (text_bytes or b"")
            message = email.message_from_bytes(raw)
            flag_text = flags.decode("utf-8", "replace") if isinstance(flags, bytes) else str(flags)
            unread = "\\Seen" not in flag_text
            items.append(summarize_message(uid, message, unread=unread))
        return items


def _imap_connect(settings: EmailSettings) -> imaplib.IMAP4:
    try:
        if settings.use_ssl:
            client: imaplib.IMAP4 = imaplib.IMAP4_SSL(
                settings.host, settings.port, timeout=IMAP_TIMEOUT_SECONDS
            )
        else:
            client = imaplib.IMAP4(settings.host, settings.port, timeout=IMAP_TIMEOUT_SECONDS)
            client.starttls()
    except Exception as exc:  # noqa: BLE001
        raise MailboxError(
            f"Could not connect to IMAP server {settings.host}:{settings.port}."
        ) from exc
    return client


def _uid_list(data: list[Any] | None) -> list[str]:
    if not data or data[0] is None:
        return []
    raw = data[0]
    text = raw.decode("ascii", "replace") if isinstance(raw, bytes) else str(raw)
    return [part for part in text.split() if part]


def _imap_quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _rfc822_from_fetch(data: list[Any] | None) -> tuple[bytes | None, bytes]:
    flags = b""
    if not data:
        return None, flags
    for item in data:
        if isinstance(item, tuple) and len(item) >= 2 and isinstance(item[1], (bytes, bytearray)):
            meta = item[0] if isinstance(item[0], (bytes, bytearray)) else str(item[0]).encode()
            flags = meta
            return bytes(item[1]), flags
        if isinstance(item, (bytes, bytearray)) and b"FLAGS" in item:
            flags = bytes(item)
    return None, flags


def _header_and_text(data: list[Any] | None) -> tuple[bytes | None, bytes | None, bytes]:
    header = None
    text = None
    flags = b""
    if not data:
        return None, None, flags
    for item in data:
        if not isinstance(item, tuple) or len(item) < 2:
            if isinstance(item, (bytes, bytearray)):
                flags = bytes(item)
            continue
        meta = item[0] if isinstance(item[0], (bytes, bytearray)) else str(item[0]).encode()
        payload = item[1] if isinstance(item[1], (bytes, bytearray)) else b""
        flags = meta
        meta_text = meta.decode("utf-8", "replace").upper()
        if "HEADER" in meta_text:
            header = bytes(payload)
        elif "TEXT" in meta_text:
            text = bytes(payload)
        elif header is None:
            header = bytes(payload)
    return header, text, flags
