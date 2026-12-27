"""Google OAuth PKCE helpers and live Gmail message parsing."""

from __future__ import annotations

import base64
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

from local_agent.config import load_settings
from local_agent.email_mailbox import email_status, list_email, triage_mailbox
from local_agent.gmail_oauth import (
    build_auth_url,
    exchange_code,
    generate_pkce,
    gmail_connected,
    google_status,
    list_gmail,
    parse_gmail_message,
    refresh_access_token,
    save_client_config,
    start_oauth,
)
from local_agent.web.app import create_app


def test_pkce_challenge_is_s256() -> None:
    verifier, challenge = generate_pkce()
    assert 43 <= len(verifier) <= 128
    assert "=" not in challenge
    assert challenge != verifier
    again = generate_pkce()
    assert again[0] != verifier


def test_auth_url_contains_pkce_and_gmail_scopes() -> None:
    url = build_auth_url(
        client_id="desktop-client.apps.googleusercontent.com",
        redirect_uri="http://127.0.0.1:8765/api/auth/google/callback",
        state="csrf-state",
        code_challenge="challenge-value",
    )
    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    assert parsed.netloc == "accounts.google.com"
    assert query["code_challenge_method"] == ["S256"]
    assert query["code_challenge"] == ["challenge-value"]
    assert query["state"] == ["csrf-state"]
    assert query["access_type"] == ["offline"]
    assert query["prompt"] == ["consent"]
    assert "gmail.readonly" in query["scope"][0]
    assert query["redirect_uri"] == ["http://127.0.0.1:8765/api/auth/google/callback"]


def test_callback_rejects_unknown_state() -> None:
    with pytest.raises(Exception, match="state"):
        exchange_code(code="abc", state="missing")


def test_token_exchange_and_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    save_client_config(client_id="desktop-client.apps.googleusercontent.com", client_secret="secret")
    started = start_oauth(
        redirect_uri="http://127.0.0.1:8765/api/auth/google/callback",
        open_browser=False,
    )
    calls: list[dict[str, Any]] = []

    class _Response:
        def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
            self._payload = payload
            self.status_code = status_code

        def json(self) -> dict[str, Any]:
            return self._payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError("http error")

    class _Client:
        def __init__(self, timeout: object = None) -> None:
            self.timeout = timeout

        def __enter__(self) -> _Client:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def post(self, url: str, data: dict[str, str] | None = None) -> _Response:
            calls.append({"url": url, "data": data or {}})
            if data and data.get("grant_type") == "refresh_token":
                return _Response(
                    {
                        "access_token": "fresh-token",
                        "expires_in": 3600,
                        "token_type": "Bearer",
                    }
                )
            return _Response(
                {
                    "access_token": "access-token",
                    "refresh_token": "refresh-token",
                    "expires_in": 3600,
                    "token_type": "Bearer",
                }
            )

        def get(self, url: str, headers: dict[str, str] | None = None) -> _Response:
            return _Response({"email": "austin@gmail.com"})

    monkeypatch.setattr("local_agent.gmail_oauth.httpx.Client", _Client)
    tokens = exchange_code(code="auth-code", state=started["state"])
    assert tokens["access_token"] == "access-token"
    assert tokens["refresh_token"] == "refresh-token"
    assert tokens["email"] == "austin@gmail.com"
    assert gmail_connected() is True
    assert google_status()["connected"] is True
    refreshed = refresh_access_token()
    assert refreshed["access_token"] == "fresh-token"
    assert any(call["data"].get("code_verifier") for call in calls)


def _b64(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii").rstrip("=")


def test_parse_gmail_message_reads_headers_and_body() -> None:
    payload = {
        "id": "msg-1",
        "snippet": "Please reply today",
        "labelIds": ["INBOX", "UNREAD"],
        "payload": {
            "headers": [
                {"name": "From", "value": "Pat <pat@example.com>"},
                {"name": "To", "value": "austin@gmail.com"},
                {"name": "Subject", "value": "Need a reply"},
                {"name": "Date", "value": "Sun, 27 Dec 2026 10:00:00 +0000"},
            ],
            "mimeType": "text/plain",
            "body": {"data": _b64("Can you reply today?")},
        },
    }
    summary = parse_gmail_message(payload, include_body=False)
    assert summary["uid"] == "msg-1"
    assert summary["subject"] == "Need a reply"
    assert summary["unread"] is True
    full = parse_gmail_message(payload, include_body=True)
    assert "reply today" in full["body"]


def test_list_gmail_uses_live_api(monkeypatch: pytest.MonkeyPatch) -> None:
    save_client_config(client_id="desktop-client.apps.googleusercontent.com")
    started = start_oauth(
        redirect_uri="http://127.0.0.1:8765/api/auth/google/callback",
        open_browser=False,
    )

    class _Response:
        def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
            self._payload = payload
            self.status_code = status_code

        def json(self) -> dict[str, Any]:
            return self._payload

        def raise_for_status(self) -> None:
            return None

    class _Client:
        def __init__(self, timeout: object = None) -> None:
            return None

        def __enter__(self) -> _Client:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def post(self, url: str, data: dict[str, str] | None = None) -> _Response:
            return _Response(
                {
                    "access_token": "access-token",
                    "refresh_token": "refresh-token",
                    "expires_in": 3600,
                }
            )

        def get(
            self,
            url: str,
            headers: dict[str, str] | None = None,
            params: dict[str, Any] | None = None,
        ) -> _Response:
            if url.endswith("/userinfo") or url.endswith("/profile"):
                return _Response({"email": "austin@gmail.com", "emailAddress": "austin@gmail.com"})
            if url.endswith("/messages"):
                return _Response({"messages": [{"id": "msg-1"}]})
            return _Response(
                {
                    "id": "msg-1",
                    "snippet": "Live Gmail snippet",
                    "labelIds": ["INBOX"],
                    "payload": {
                        "headers": [
                            {"name": "From", "value": "live@example.com"},
                            {"name": "Subject", "value": "Live inbox"},
                            {"name": "Date", "value": "Sun, 27 Dec 2026 11:00:00 +0000"},
                        ],
                        "body": {"data": _b64("This came from Gmail.")},
                    },
                }
            )

    monkeypatch.setattr("local_agent.gmail_oauth.httpx.Client", _Client)
    exchange_code(code="auth-code", state=started["state"])
    listed = list_gmail(limit=5)
    assert listed["backend"] == "gmail"
    assert listed["items"][0]["subject"] == "Live inbox"
    mailbox = list_email(limit=5)
    assert mailbox["items"][0]["source"] == "mailbox"
    status = email_status(connect=False)
    assert status["backend"] == "gmail"
    triaged = triage_mailbox()
    assert triaged["items"][0]["title"] == "Live inbox"


def test_google_status_and_disconnect_endpoints(sample_workspace, tmp_path) -> None:
    settings = load_settings(workspace=sample_workspace, runs_dir=tmp_path / "runs")
    with TestClient(create_app(settings)) as client:
        status = client.get("/api/auth/google/status")
        assert status.status_code == 200
        assert status.json()["connected"] is False
        saved = client.post(
            "/api/auth/google/client",
            json={"client_id": "desktop-client.apps.googleusercontent.com"},
        )
        assert saved.status_code == 200
        started = client.post(
            "/api/auth/google/start",
            json={"open_browser": False},
        )
        assert started.status_code == 200
        assert "accounts.google.com" in started.json()["auth_url"]
        callback = client.get("/api/auth/google/callback", params={"code": "x", "state": "bad"})
        assert callback.status_code == 400
        disconnected = client.post("/api/auth/google/disconnect")
        assert disconnected.status_code == 200
        assert disconnected.json()["connected"] is False
