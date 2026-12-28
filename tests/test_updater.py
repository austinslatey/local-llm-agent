"""Self-updater version checks, GitHub release parsing, and checksum verification."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from local_agent import __version__
from local_agent.config import load_settings
from local_agent.updater import (
    CREATE_NEW_PROCESS_GROUP,
    CREATE_NO_WINDOW,
    UpdateCheckResult,
    check_for_update,
    clean_relaunch_env,
    download_and_stage_update,
    is_newer_version,
    launch_windows_updater,
    parse_release_payload,
    parse_version,
    release_tag_matches_package_version,
    render_windows_updater_script,
    versions_equal,
    write_windows_updater_script,
)
from local_agent.web.app import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]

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


def test_release_tag_must_match_packaged_version() -> None:
    assert versions_equal("v0.1.12", "0.1.12") is True
    assert release_tag_matches_package_version("v0.1.12", "0.1.12") is True
    # v0.1.11 was tagged while the packaged app still reported 0.1.10.
    assert release_tag_matches_package_version("v0.1.11", "0.1.10") is False
    assert is_newer_version("v0.1.11", "0.1.10") is True


def test_source_version_strings_match_and_are_newer_than_v0_1_11() -> None:
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    html = (REPO_ROOT / "src" / "local_agent" / "web" / "static" / "index.html").read_text(
        encoding="utf-8"
    )
    app_js = (REPO_ROOT / "src" / "local_agent" / "web" / "static" / "app.js").read_text(
        encoding="utf-8"
    )
    assert f'version = "{__version__}"' in pyproject
    assert f"v{__version__}" in html
    assert f'"v{__version__}"' in app_js
    assert f'current_version: "{__version__}"' in app_js
    assert is_newer_version(__version__, "0.1.11") is True
    assert release_tag_matches_package_version(f"v{__version__}", __version__) is True


def test_stale_packaged_version_keeps_offering_the_same_github_release() -> None:
    payload = {
        **RELEASE_PAYLOAD,
        "tag_name": "v0.1.11",
        "html_url": "https://github.com/austinslatey/local-llm-agent/releases/tag/v0.1.11",
        "body": "Windows build tagged v0.1.11.",
    }
    offered = parse_release_payload(payload, current_version="0.1.10")
    assert offered.latest_version == "0.1.11"
    assert offered.update_available is True
    # Installing that asset restarted a binary that still reported 0.1.10.
    after_restart = parse_release_payload(payload, current_version="0.1.10")
    assert after_restart.update_available is True
    assert after_restart.current_version == "0.1.10"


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


def test_download_and_stage_update_rejects_identical_running_exe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"same-windows-exe"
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
    target.write_bytes(payload)
    with pytest.raises(ValueError, match="identical to the running executable"):
        download_and_stage_update(
            "https://example.test/LocalLLMAgent.exe",
            "https://example.test/LocalLLMAgent-SHA256.txt",
            target_exe=target,
        )
    assert target.read_bytes() == payload
    assert not (tmp_path / "LocalLLMAgent.exe.update").exists()


def test_clean_relaunch_env_strips_pyinstaller_vars_and_meipass_path() -> None:
    meipass = os.path.join(os.sep, "tmp", "_MEI00008d282")
    other = os.path.join(os.sep, "usr", "bin")
    cleaned = clean_relaunch_env(
        {
            "_MEIPASS2": meipass,
            "_PYI_APPLICATION_HOME_DIR": meipass,
            "_PYI_ARCHIVE_FILE": os.path.join(os.sep, "apps", "LocalLLMAgent.exe"),
            "_PYI_PARENT_PROCESS_LEVEL": "1",
            "_PYI_SPLASH_IPC": "42",
            "_PYI_FUTURE_FLAG": "keep-out",
            "PYTHONHOME": meipass,
            "PYTHONPATH": meipass,
            "TCL_LIBRARY": os.path.join(meipass, "_tcl_data"),
            "TK_LIBRARY": os.path.join(meipass, "_tk_data"),
            "PATH": os.pathsep.join([meipass, other, os.path.join(os.sep, "bin")]),
            "KEEP_ME": "yes",
        },
        meipass=meipass,
    )
    assert "_MEIPASS2" not in cleaned
    assert "_PYI_APPLICATION_HOME_DIR" not in cleaned
    assert "_PYI_ARCHIVE_FILE" not in cleaned
    assert "_PYI_PARENT_PROCESS_LEVEL" not in cleaned
    assert "_PYI_SPLASH_IPC" not in cleaned
    assert "_PYI_FUTURE_FLAG" not in cleaned
    assert "PYTHONHOME" not in cleaned
    assert "PYTHONPATH" not in cleaned
    assert "TCL_LIBRARY" not in cleaned
    assert "TK_LIBRARY" not in cleaned
    assert meipass not in cleaned["PATH"].split(os.pathsep)
    assert other in cleaned["PATH"].split(os.pathsep)
    assert cleaned["KEEP_ME"] == "yes"
    assert cleaned["PYINSTALLER_RESET_ENVIRONMENT"] == "1"


def test_clean_relaunch_env_strips_path_key_and_uses_sys_meipass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meipass = "/tmp/_MEIabc123"
    monkeypatch.setattr("local_agent.updater.sys._MEIPASS", meipass, raising=False)
    cleaned = clean_relaunch_env(
        {
            "Path": os.pathsep.join([meipass, "/usr/bin"]),
            "_MEIPASS2": meipass,
        }
    )
    assert "_MEIPASS2" not in cleaned
    assert meipass not in cleaned["Path"].split(os.pathsep)
    assert "/usr/bin" in cleaned["Path"].split(os.pathsep)
    assert cleaned["PYINSTALLER_RESET_ENVIRONMENT"] == "1"


def test_windows_updater_script_clears_pyinstaller_env_before_relaunch(tmp_path: Path) -> None:
    staged = tmp_path / "LocalLLMAgent.exe.update"
    current = tmp_path / "LocalLLMAgent.exe"
    script = render_windows_updater_script(staged, current, pid=4242)
    start = 'start "" "%CURRENT%"'
    assert start in script
    before_start = script.split(start, 1)[0]
    for assignment in (
        'set "_MEIPASS2="',
        'set "_PYI_APPLICATION_HOME_DIR="',
        'set "_PYI_ARCHIVE_FILE="',
        'set "_PYI_PARENT_PROCESS_LEVEL="',
        'set "_PYI_SPLASH_IPC="',
        'set "PYTHONHOME="',
        'set "PYTHONPATH="',
        'set "PYINSTALLER_RESET_ENVIRONMENT=1"',
    ):
        assert assignment in before_start
        assert before_start.rfind(assignment) > before_start.rfind(":launch")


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
    env = kwargs["env"]
    assert isinstance(env, dict)
    assert env.get("PYINSTALLER_RESET_ENVIRONMENT") == "1"
    assert "_MEIPASS2" not in env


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
