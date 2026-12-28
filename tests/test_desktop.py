"""Desktop launcher, frozen resource paths, and landing-page modal checks."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from local_agent import __version__
from local_agent.config import load_settings
from local_agent.desktop import (
    frozen_resource_root,
    open_desktop_window,
    port_is_available,
    pywebview_available,
    resolve_dataset_path,
    resolve_prompts_dir,
    resolve_sample_workspace,
    resolve_static_dir,
    select_port,
    smoke_test_ui_server,
    wait_until_ready,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LANDING_PAGE = REPO_ROOT / "docs" / "index.html"
DOWNLOAD_URL = "https://github.com/austinslatey/local-llm-agent/releases/latest/download/LocalLLMAgent.exe"
RELEASES_URL = "https://github.com/austinslatey/local-llm-agent/releases/latest"


def test_select_port_uses_preferred_when_free() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        preferred = int(probe.getsockname()[1])
    assert port_is_available("127.0.0.1", preferred) is True
    assert select_port("127.0.0.1", preferred) == preferred


def test_select_port_falls_back_when_preferred_is_busy() -> None:
    # Bind and listen on a real socket. SO_REUSEADDR matches typical servers and
    # is the Windows case where a reuse-enabled probe would steal the port.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
        holder.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        holder.bind(("127.0.0.1", 0))
        holder.listen(1)
        busy = int(holder.getsockname()[1])
        assert port_is_available("127.0.0.1", busy) is False
        chosen = select_port("127.0.0.1", busy)
        assert chosen != busy
        assert chosen > 0
        assert port_is_available("127.0.0.1", chosen) is True


def test_resource_paths_resolve_from_source_tree() -> None:
    assert resolve_static_dir().is_dir()
    assert (resolve_static_dir() / "index.html").is_file()
    assert resolve_prompts_dir().is_dir()
    assert (resolve_prompts_dir() / "system_v1.md").is_file()
    assert resolve_sample_workspace().is_dir()
    assert (resolve_sample_workspace() / "TASKS.md").is_file()
    assert resolve_dataset_path().is_file()


def test_frozen_resource_paths_use_meipass(tmp_path: Path, monkeypatch) -> None:
    static = tmp_path / "local_agent" / "web" / "static"
    prompts = tmp_path / "local_agent" / "prompts"
    workspace = tmp_path / "examples" / "sample_workspace"
    dataset = tmp_path / "evals" / "dataset.jsonl"
    static.mkdir(parents=True)
    prompts.mkdir(parents=True)
    workspace.mkdir(parents=True)
    dataset.parent.mkdir(parents=True)
    (static / "index.html").write_text("<html></html>", encoding="utf-8")
    (prompts / "system_v1.md").write_text("prompt", encoding="utf-8")
    (workspace / "TASKS.md").write_text("tasks", encoding="utf-8")
    dataset.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)

    assert frozen_resource_root() == tmp_path
    assert resolve_static_dir() == static
    assert resolve_prompts_dir() == prompts
    assert resolve_sample_workspace() == workspace
    assert resolve_dataset_path() == dataset


def test_open_desktop_window_falls_back_when_pywebview_missing(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "webview", None)
    assert pywebview_available() is False
    assert open_desktop_window("http://127.0.0.1:8765") is False


class _HealthOnlyHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
        if self.path == "/api/health":
            body = json.dumps({"ok": True}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A003
        return


def test_wait_until_ready_polls_health_endpoint() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _HealthOnlyHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        wait_until_ready(f"http://{host}:{port}", timeout=2.0)
    finally:
        server.shutdown()
        thread.join(timeout=2.0)


def test_wait_until_ready_fails_fast_on_server_thread_exception() -> None:
    server_error: list[BaseException] = [RuntimeError("uvicorn failed to bind")]
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="uvicorn failed to bind"):
        wait_until_ready(
            "http://127.0.0.1:1",
            timeout=5.0,
            server_error=server_error,
        )
    assert time.monotonic() - started < 1.0


def test_wait_until_ready_fails_fast_when_server_thread_exits() -> None:
    thread = threading.Thread(target=lambda: None, name="dead-ui-server")
    thread.start()
    thread.join(timeout=1.0)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="exited before becoming ready"):
        wait_until_ready("http://127.0.0.1:1", timeout=5.0, thread=thread)
    assert time.monotonic() - started < 1.0


def test_smoke_test_ui_server_serves_health_and_status(
    sample_workspace: Path, tmp_path: Path
) -> None:
    settings = load_settings(workspace=sample_workspace, runs_dir=tmp_path / "runs")
    smoke_test_ui_server(settings, port=0)


def test_desktop_entry_version_flag_reports_package_version(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "packaging" / "desktop_entry.py"), "--version"],
        cwd=tmp_path,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == __version__
    assert (tmp_path / "LocalLLMAgent-version.txt").read_text(encoding="utf-8").strip() == __version__


def test_landing_page_contains_smartscreen_modal_and_download_urls() -> None:
    html = LANDING_PAGE.read_text(encoding="utf-8")
    assert 'id="smartscreen-modal"' in html
    assert "Windows SmartScreen Notice" in html
    assert "Windows protected your PC" in html
    assert "More info" in html
    assert "Run anyway" in html
    assert "Continue &amp; Download LocalLLMAgent.exe" in html
    assert DOWNLOAD_URL in html
    assert RELEASES_URL in html
    assert "js-download" in html
    assert "media/dashboard-demo.mp4" in html
