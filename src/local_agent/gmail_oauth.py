"""Google OAuth 2.0 PKCE loopback flow and Gmail REST helpers.

Credentials are stored in the per-user app data directory, never in the repo.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import time
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx

from local_agent.config import load_env, user_data_dir

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
USERINFO_URL = "https://www.googleapis.com/oauth2/v2/userinfo"
GMAIL_API = "https://gmail.googleapis.com/gmail/v1/users/me"
SCOPES = "https://www.googleapis.com/auth/gmail.readonly email profile"
TOKEN_SKEW_SECONDS = 60
HTTP_TIMEOUT = httpx.Timeout(connect=8.0, read=20.0, write=20.0, pool=8.0)
MAX_LIST = 25
DEFAULT_LIST = 10
MAX_BODY_CHARS = 20_000

CONNECT_HINT = (
    "Email is not configured. No email account is connected. Open Settings → Email & Accounts "
    "and Sign in with Google (Gmail) or connect Other Email (IMAP)."
)

_pending: dict[str, dict[str, Any]] = {}


class GmailOAuthError(ValueError):
    """Raised when Google OAuth or a Gmail API call fails."""


def credentials_dir() -> Path:
    path = user_data_dir()
    path.mkdir(parents=True, exist_ok=True)
    return path


def client_config_path() -> Path:
    return credentials_dir() / "google_oauth_client.json"


def token_path() -> Path:
    return credentials_dir() / "google_oauth_tokens.json"


def _write_secret_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    if os.name != "nt":
        os.chmod(path, 0o600)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def generate_pkce() -> tuple[str, str]:
    """Return a PKCE code_verifier and S256 code_challenge."""
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def generate_state() -> str:
    return secrets.token_urlsafe(24)


def load_client_config() -> dict[str, str]:
    load_env()
    stored = _read_json(client_config_path())
    client_id = (
        (os.getenv("GOOGLE_OAUTH_CLIENT_ID") or "").strip()
        or str(stored.get("client_id") or "").strip()
    )
    client_secret = (
        (os.getenv("GOOGLE_OAUTH_CLIENT_SECRET") or "").strip()
        or str(stored.get("client_secret") or "").strip()
    )
    return {"client_id": client_id, "client_secret": client_secret}


def save_client_config(*, client_id: str, client_secret: str | None = None) -> dict[str, str]:
    cleaned_id = (client_id or "").strip()
    if not cleaned_id:
        raise GmailOAuthError("Google OAuth Client ID is required.")
    payload = {
        "client_id": cleaned_id,
        "client_secret": (client_secret or "").strip(),
    }
    _write_secret_json(client_config_path(), payload)
    return {"client_id": cleaned_id, "has_client_secret": bool(payload["client_secret"])}


def build_auth_url(
    *,
    client_id: str,
    redirect_uri: str,
    state: str,
    code_challenge: str,
) -> str:
    if not client_id:
        raise GmailOAuthError("Google OAuth Client ID is required.")
    query = urlencode(
        {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": SCOPES,
            "state": state,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
            "access_type": "offline",
            "prompt": "consent",
        }
    )
    return f"{AUTH_URL}?{query}"


def start_oauth(
    *,
    redirect_uri: str,
    client_id: str | None = None,
    client_secret: str | None = None,
    open_browser: bool = True,
) -> dict[str, Any]:
    config = load_client_config()
    resolved_id = (client_id or config["client_id"]).strip()
    resolved_secret = (client_secret if client_secret is not None else config["client_secret"]).strip()
    if not resolved_id:
        raise GmailOAuthError(
            "Add your Google Cloud Desktop OAuth Client ID in Settings → Email & Accounts first."
        )
    if client_id:
        save_client_config(client_id=resolved_id, client_secret=resolved_secret)
    verifier, challenge = generate_pkce()
    state = generate_state()
    auth_url = build_auth_url(
        client_id=resolved_id,
        redirect_uri=redirect_uri,
        state=state,
        code_challenge=challenge,
    )
    _pending[state] = {
        "code_verifier": verifier,
        "redirect_uri": redirect_uri,
        "client_id": resolved_id,
        "client_secret": resolved_secret,
        "created_at": time.time(),
    }
    if open_browser:
        webbrowser.open(auth_url)
    return {"ok": True, "auth_url": auth_url, "state": state, "redirect_uri": redirect_uri}


def _token_request(data: dict[str, str]) -> dict[str, Any]:
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT) as client:
            response = client.post(TOKEN_URL, data=data)
    except httpx.HTTPError as exc:
        raise GmailOAuthError(f"Could not reach Google token endpoint: {exc}") from exc
    payload: dict[str, Any]
    try:
        payload = response.json()
    except ValueError as exc:
        raise GmailOAuthError("Google token endpoint returned invalid JSON.") from exc
    if response.status_code >= 400 or not isinstance(payload, dict) or payload.get("error"):
        detail = ""
        if isinstance(payload, dict):
            detail = str(payload.get("error_description") or payload.get("error") or "")
        raise GmailOAuthError(detail or f"Google token exchange failed ({response.status_code}).")
    return payload


def exchange_code(*, code: str, state: str) -> dict[str, Any]:
    pending = _pending.pop(state, None)
    if pending is None:
        raise GmailOAuthError("OAuth state is invalid or expired. Start Sign in with Google again.")
    data = {
        "code": code,
        "client_id": pending["client_id"],
        "redirect_uri": pending["redirect_uri"],
        "grant_type": "authorization_code",
        "code_verifier": pending["code_verifier"],
    }
    if pending.get("client_secret"):
        data["client_secret"] = pending["client_secret"]
    tokens = _token_request(data)
    return _store_tokens(tokens, client_id=pending["client_id"], client_secret=pending["client_secret"])


def refresh_access_token(stored: dict[str, Any] | None = None) -> dict[str, Any]:
    current = stored or load_tokens()
    refresh = str(current.get("refresh_token") or "").strip()
    if not refresh:
        raise GmailOAuthError("Gmail is connected without a refresh token. Sign in with Google again.")
    config = load_client_config()
    client_id = str(current.get("client_id") or config["client_id"]).strip()
    client_secret = str(current.get("client_secret") or config["client_secret"]).strip()
    if not client_id:
        raise GmailOAuthError("Google OAuth Client ID is missing.")
    data = {
        "refresh_token": refresh,
        "client_id": client_id,
        "grant_type": "refresh_token",
    }
    if client_secret:
        data["client_secret"] = client_secret
    tokens = _token_request(data)
    if not tokens.get("refresh_token"):
        tokens["refresh_token"] = refresh
    return _store_tokens(tokens, client_id=client_id, client_secret=client_secret)


def _store_tokens(
    tokens: dict[str, Any],
    *,
    client_id: str,
    client_secret: str,
) -> dict[str, Any]:
    access = str(tokens.get("access_token") or "").strip()
    if not access:
        raise GmailOAuthError("Google did not return an access token.")
    expires_in = int(tokens.get("expires_in") or 3600)
    email = str(tokens.get("email") or "").strip() or fetch_user_email(access)
    payload = {
        "access_token": access,
        "refresh_token": str(tokens.get("refresh_token") or load_tokens().get("refresh_token") or ""),
        "token_type": str(tokens.get("token_type") or "Bearer"),
        "expires_at": time.time() + max(30, expires_in),
        "scope": str(tokens.get("scope") or SCOPES),
        "email": email,
        "client_id": client_id,
        "client_secret": client_secret,
    }
    _write_secret_json(token_path(), payload)
    return payload


def load_tokens() -> dict[str, Any]:
    return _read_json(token_path())


def gmail_connected() -> bool:
    tokens = load_tokens()
    return bool(tokens.get("access_token") or tokens.get("refresh_token"))


def disconnect_gmail() -> dict[str, Any]:
    path = token_path()
    if path.is_file():
        path.unlink()
    return google_status()


def google_status() -> dict[str, Any]:
    config = load_client_config()
    tokens = load_tokens()
    connected = gmail_connected()
    return {
        "ok": True,
        "configured": bool(config["client_id"]),
        "connected": connected,
        "email": tokens.get("email") or None,
        "has_client_id": bool(config["client_id"]),
        "has_client_secret": bool(config["client_secret"]),
        "client_id": config["client_id"] or None,
        "source": "gmail" if connected else None,
        "message": (
            f"Connected to Gmail as {tokens.get('email')}."
            if connected and tokens.get("email")
            else "Gmail is connected."
            if connected
            else "Gmail is not connected."
        ),
    }


def valid_access_token() -> str:
    tokens = load_tokens()
    access = str(tokens.get("access_token") or "").strip()
    expires_at = float(tokens.get("expires_at") or 0)
    if access and expires_at - TOKEN_SKEW_SECONDS > time.time():
        return access
    refreshed = refresh_access_token(tokens)
    return str(refreshed["access_token"])


def fetch_user_email(access_token: str) -> str:
    headers = {"Authorization": f"Bearer {access_token}"}
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT) as client:
            response = client.get(USERINFO_URL, headers=headers)
            if response.status_code < 400:
                payload = response.json()
                email = str((payload or {}).get("email") or "").strip()
                if email:
                    return email
            profile = client.get(f"{GMAIL_API}/profile", headers=headers)
            profile.raise_for_status()
            payload = profile.json()
            return str((payload or {}).get("emailAddress") or "").strip()
    except httpx.HTTPError as exc:
        raise GmailOAuthError(f"Could not read the Google account email: {exc}") from exc


def _gmail_get(path: str, *, params: dict[str, Any] | None = None) -> dict[str, Any]:
    token = valid_access_token()
    headers = {"Authorization": f"Bearer {token}"}
    url = path if path.startswith("http") else f"{GMAIL_API}{path}"
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT) as client:
            response = client.get(url, headers=headers, params=params)
            if response.status_code == 401:
                token = refresh_access_token()["access_token"]
                headers = {"Authorization": f"Bearer {token}"}
                response = client.get(url, headers=headers, params=params)
            response.raise_for_status()
            payload = response.json()
    except httpx.HTTPError as exc:
        raise GmailOAuthError(f"Gmail API request failed: {exc}") from exc
    if not isinstance(payload, dict):
        raise GmailOAuthError("Gmail API returned an unexpected payload.")
    return payload


def _b64url_decode(data: str) -> str:
    padded = data + "=" * (-len(data) % 4)
    raw = base64.urlsafe_b64decode(padded.encode("ascii"))
    return raw.decode("utf-8", errors="replace")


def _headers_map(payload: dict[str, Any]) -> dict[str, str]:
    headers = {}
    for item in ((payload.get("payload") or {}).get("headers") or []):
        if isinstance(item, dict) and item.get("name"):
            headers[str(item["name"]).lower()] = str(item.get("value") or "")
    return headers


def _walk_parts(part: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [part]
    for child in part.get("parts") or []:
        if isinstance(child, dict):
            rows.extend(_walk_parts(child))
    return rows


def _strip_html(text: str) -> str:
    import re

    cleaned = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", text)
    cleaned = re.sub(r"(?s)<[^>]+>", " ", cleaned)
    return " ".join(cleaned.split())


def extract_gmail_body(message: dict[str, Any]) -> str:
    payload = message.get("payload") if isinstance(message.get("payload"), dict) else {}
    plain = ""
    html = ""
    for part in _walk_parts(payload or {}):
        mime = str(part.get("mimeType") or "")
        data = ((part.get("body") or {}) if isinstance(part.get("body"), dict) else {}).get("data")
        if not data:
            continue
        text = _b64url_decode(str(data))
        if mime == "text/plain" and not plain:
            plain = text
        elif mime == "text/html" and not html:
            html = _strip_html(text)
    body = plain or html or str(message.get("snippet") or "")
    if len(body) > MAX_BODY_CHARS:
        return body[: MAX_BODY_CHARS - 3] + "..."
    return body


def parse_gmail_message(message: dict[str, Any], *, include_body: bool = False) -> dict[str, Any]:
    headers = _headers_map(message)
    labels = [str(item) for item in (message.get("labelIds") or [])]
    item: dict[str, Any] = {
        "uid": str(message.get("id") or ""),
        "from": headers.get("from", ""),
        "to": headers.get("to", ""),
        "subject": headers.get("subject") or "(no subject)",
        "date": headers.get("date", ""),
        "preview": str(message.get("snippet") or ""),
        "unread": "UNREAD" in labels,
        "source": "mailbox",
        "backend": "gmail",
    }
    if include_body:
        item["body"] = extract_gmail_body(message)
        item["message_id"] = headers.get("message-id", "")
    return item


def _list_message_ids(*, query: str, limit: int) -> list[str]:
    payload = _gmail_get(
        "/messages",
        params={"q": query, "maxResults": max(1, min(limit, MAX_LIST))},
    )
    ids = []
    for item in payload.get("messages") or []:
        if isinstance(item, dict) and item.get("id"):
            ids.append(str(item["id"]))
    return ids


def _fetch_parsed(message_id: str, *, include_body: bool) -> dict[str, Any]:
    payload = _gmail_get(
        f"/messages/{message_id}",
        params={"format": "full"},
    )
    return parse_gmail_message(payload, include_body=include_body)


def list_gmail(*, limit: int = DEFAULT_LIST, unread_only: bool = False) -> dict[str, Any]:
    if not gmail_connected():
        raise GmailOAuthError(CONNECT_HINT)
    capped = max(1, min(int(limit or DEFAULT_LIST), MAX_LIST))
    query = "in:inbox is:unread" if unread_only else "in:inbox"
    items = [_fetch_parsed(uid, include_body=False) for uid in _list_message_ids(query=query, limit=capped)]
    return {
        "ok": True,
        "configured": True,
        "source": "mailbox",
        "backend": "gmail",
        "folder": "INBOX",
        "count": len(items),
        "items": items,
        "message": (
            "Gmail inbox is empty."
            if not items
            else f"{len(items)} message(s) from the connected Gmail inbox."
        ),
    }


def search_gmail(query: str, *, limit: int = DEFAULT_LIST) -> dict[str, Any]:
    needle = (query or "").strip()
    if not needle:
        raise GmailOAuthError("search_email requires a non-empty query.")
    if not gmail_connected():
        raise GmailOAuthError(CONNECT_HINT)
    capped = max(1, min(int(limit or DEFAULT_LIST), MAX_LIST))
    items = [
        _fetch_parsed(uid, include_body=False)
        for uid in _list_message_ids(query=f"in:inbox {needle}", limit=capped)
    ]
    return {
        "ok": True,
        "configured": True,
        "source": "mailbox",
        "backend": "gmail",
        "query": needle,
        "count": len(items),
        "items": items,
        "message": (
            f"No Gmail messages match {needle!r}."
            if not items
            else f"{len(items)} Gmail message(s) match {needle!r}."
        ),
    }


def read_gmail(uid: str) -> dict[str, Any]:
    message_id = str(uid or "").strip()
    if not message_id:
        raise GmailOAuthError("read_email requires a message uid.")
    if not gmail_connected():
        raise GmailOAuthError(CONNECT_HINT)
    item = _fetch_parsed(message_id, include_body=True)
    return {
        "ok": True,
        "configured": True,
        "source": "mailbox",
        "backend": "gmail",
        **item,
    }


def gmail_profile_count() -> int:
    payload = _gmail_get("/profile")
    return int(payload.get("messagesTotal") or 0)
