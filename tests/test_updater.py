"""Self-updater version checks, GitHub release parsing, and checksum verification."""

from __future__ import annotations

import hashlib
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from local_agent.config import load_settings
from local_agent.updater import (
    CREATE_NEW_PROCESS_GROUP,
    CREATE_NO_WINDOW,
    UpdateCheckResult,
    check_for_update,
    download_and_stage_update,
    is_newer_version,
    launch_windows_updater,
    parse_release_payload,
    parse_version,
    render_windows_updater_script,
    write_windows_updater_script,
)
from local_agent.web.app import create_app

RELEASE_PAYLOAD = {
    "tag_name": "v0.1.3",
    "html_url": "https://github.com/austinslatey/local-llm-agent/releases/tag/v0.1.3",
    "body": "Chatbot studio and in-app updates.",
    "assets": [
        {
            "name": "LocalLLMAgent.exe",
            "browser_download_url": "https://example.test/LocalLLMAgent.exe",
        },
        {
            "name": "LocalLLMAgent-SHA256.txt",
            "browser_download_url": "https://example.test/LocalLLMAgent-SHA256.txt",
        },
    ],
}


def test_parse_version_strips_v_prefix() -> None:
    assert parse_version("v0.1.2") == (0, 1, 2)
    assert parse_version("0.1.2") == (0, 1, 2)
    assert parse_version("v0.1.2-beta") == (0, 1, 2)


def test_is_newer_version_compares_dotted_tags() -> None:
    assert is_newer_version("v0.1.2", "0.1.1") is True
    assert is_newer_version("0.1.2", "v0.1.2") is False
    assert is_newer_version("0.1.1", "0.1.2") is False
    assert is_newer_version("0.2.0", "0.1.9") is True


def test_parse_release_payload_finds_exe_and_checksum() -> None:
    result = parse_release_payload(RELEASE_PAYLOAD, current_version="0.1.2")
    assert result.latest_version == "0.1.3"
    assert result.update_available is True
    assert result.download_url == "https://example.test/LocalLLMAgent.exe"
    assert result.checksum_url == "https://example.test/LocalLLMAgent-SHA256.txt"
    assert result.release_url.endswith("/v0.1.3")
    assert "Chatbot studio" in (result.release_notes or "")


def test_check_for_update_reads_github_json(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "User-Agent" in request.headers
        assert request.headers["User-Agent"].startswith("LocalLLMAgent/")
        return httpx.Response(200, json=RELEASE_PAYLOAD)

    transport = httpx.MockTransport(handler)

    def fake_client(version: str, timeout: float) -> httpx.Client:
        return httpx.Client(
            transport=transport,
            timeout=timeout,
            headers={"User-Agent": f"LocalLLMAgent/{version}"},
        )

    monkeypatch.setattr("local_agent.updater._http_client", fake_client)
    result = check_for_update(current_version="0.1.2")
    assert result.error is None
    assert result.update_available is True
    assert result.download_url.endswith("LocalLLMAgent.exe")


def test_check_for_update_never_raises_when_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline")

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "local_agent.updater._http_client",
        lambda version, timeout: httpx.Client(transport=transport, timeout=timeout),
    )
    result = check_for_update(current_version="0.1.2")
    assert result.update_available is False
    assert result.error
    assert result.current_version == "0.1.2"


def test_download_and_stage_update_verifies_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"fake-windows-exe"
    digest = hashlib.sha256(payload).hexdigest()

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith(".txt"):
            return httpx.Response(200, text=f"{digest}  LocalLLMAgent.exe\n")
        return httpx.Response(200, content=payload)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "local_agent.updater._http_client",
        lambda version, timeout: httpx.Client(transport=transport, timeout=timeout),
    )
    target = tmp_path / "LocalLLMAgent.exe"
    target.write_bytes(b"old")
    staged = download_and_stage_update(
        "https://example.test/LocalLLMAgent.exe",
        "https://example.test/LocalLLMAgent-SHA256.txt",
        target_exe=target,
    )
    assert staged.is_file()
    assert staged.read_bytes() == payload


def test_download_and_stage_update_rejects_bad_checksum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith(".txt"):
            return httpx.Response(200, text="0" * 64 + "  LocalLLMAgent.exe\n")
        return httpx.Response(200, content=b"tampered")

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "local_agent.updater._http_client",
        lambda version, timeout: httpx.Client(transport=transport, timeout=timeout),
    )
    target = tmp_path / "LocalLLMAgent.exe"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download_and_stage_update(
            "https://example.test/LocalLLMAgent.exe",
            "https://example.test/LocalLLMAgent-SHA256.txt",
            target_exe=target,
        )
    assert not (tmp_path / "LocalLLMAgent.exe.update").exists()


def test_windows_updater_script_waits_replaces_and_relaunches(tmp_path: Path) -> None:
    staged = tmp_path / "LocalLLMAgent.exe.update"
    current = tmp_path / "LocalLLMAgent.exe"
    script = render_windows_updater_script(staged, current, pid=4242)
    assert "PID=4242" in script
    assert "tasklist" in script
    assert "ping -n 2 127.0.0.1" in script
    assert 'move /Y "%STAGED%" "%CURRENT%"' in script
    assert 'start "" "%CURRENT%"' in script
    assert 'del "%~f0"' in script
    # Bare `find "pid"` waits on stdin and can hang a detached updater forever.
    assert '| find "' not in script
    assert 'find "%PID%"' not in script
    assert "findstr.exe" in script
    assert '"%PIDFILE%"' in script
    written = write_windows_updater_script(staged, current, 4242, tmp_path / "update.cmd")
    assert written.is_file()
    assert "4242" in written.read_text(encoding="utf-8")


def test_launch_windows_updater_hides_console_without_detaching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged = tmp_path / "LocalLLMAgent.exe.update"
    current = tmp_path / "LocalLLMAgent.exe"
    staged.write_bytes(b"new")
    current.write_bytes(b"old")
    captured: dict[str, object] = {}

    def fake_popen(*args: object, **kwargs: object) -> object:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return object()

    monkeypatch.setattr("local_agent.updater.sys.platform", "win32")
    monkeypatch.setattr("local_agent.updater.subprocess.Popen", fake_popen)
    script_path = launch_windows_updater(staged, current, 39844)
    assert script_path.is_file()
    kwargs = captured["kwargs"]
    assert isinstance(kwargs, dict)
    flags = int(kwargs["creationflags"])
    assert flags & CREATE_NO_WINDOW
    assert flags & CREATE_NEW_PROCESS_GROUP
    # DETACHED_PROCESS is 0x8; combining it ignores CREATE_NO_WINDOW.
    assert flags & 0x00000008 == 0


def test_update_check_endpoint(sample_workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_check(current_version: str | None = None, repo: str = "") -> UpdateCheckResult:
        return UpdateCheckResult(
            current_version=current_version or "0.1.2",
            latest_version="0.1.3",
            update_available=True,
            release_url="https://github.com/austinslatey/local-llm-agent/releases/tag/v0.1.3",
            release_notes="Notes",
            download_url="https://example.test/LocalLLMAgent.exe",
            checksum_url="https://example.test/LocalLLMAgent-SHA256.txt",
            can_self_update=False,
        )

    monkeypatch.setattr("local_agent.web.app.check_for_update", fake_check)
    settings = load_settings(workspace=sample_workspace, runs_dir=tmp_path / "runs")
    with TestClient(create_app(settings)) as client:
        response = client.get("/api/update/check")
        assert response.status_code == 200
        payload = response.json()
        assert payload["current_version"] == "0.1.2"
        assert payload["latest_version"] == "0.1.3"
        assert payload["update_available"] is True
        assert payload["can_self_update"] is False

        apply = client.post("/api/update/apply")
        assert apply.status_code == 200
        body = apply.json()
        assert body["status"] == "manual"
        assert "Windows .exe" in body["message"]
