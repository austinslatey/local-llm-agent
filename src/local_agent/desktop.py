"""Native desktop launcher for the local web UI."""

from __future__ import annotations

import logging
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

from local_agent.config import (
    Settings,
    bundled_dataset_path,
    bundled_prompts_dir,
    bundled_sample_workspace,
    bundled_static_dir,
    is_frozen,
    load_settings,
    resource_root,
)

LOGGER = logging.getLogger("local_agent.desktop")
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
WINDOW_TITLE = "Local LLM Agent"
WINDOW_WIDTH = 1320
WINDOW_HEIGHT = 860
WINDOW_MIN_SIZE = (960, 640)
STATUS_TIMEOUT_SECONDS = 20.0


def resolve_static_dir() -> Path:
    """Return the bundled or source web UI static directory."""
    return bundled_static_dir()


def resolve_prompts_dir() -> Path:
    """Return the bundled or source system-prompt directory."""
    return bundled_prompts_dir()


def resolve_sample_workspace() -> Path:
    """Return the bundled or source sample workspace directory."""
    return bundled_sample_workspace()


def resolve_dataset_path() -> Path:
    """Return the bundled or source eval dataset path."""
    return bundled_dataset_path()


def frozen_resource_root() -> Path:
    """Return sys._MEIPASS when frozen, otherwise the repository root."""
    return resource_root()


def port_is_available(host: str, port: int) -> bool:
    """Return True when host:port can be bound exclusively."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        # Windows SO_REUSEADDR lets a probe bind over a listening socket, so skip it.
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def select_port(host: str = DEFAULT_HOST, preferred: int = DEFAULT_PORT) -> int:
    """Use the preferred localhost port, or fall back to a free ephemeral port."""
    if preferred > 0 and port_is_available(host, preferred):
        return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def wait_until_ready(url: str, *, timeout: float = STATUS_TIMEOUT_SECONDS) -> None:
    """Block until GET {url}/api/status succeeds or timeout expires."""
    deadline = time.monotonic() + timeout
    status_url = url.rstrip("/") + "/api/status"
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(status_url, timeout=1.5) as response:
                if 200 <= response.status < 300:
                    return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
        time.sleep(0.1)
    raise TimeoutError(f"Timed out waiting for {status_url}: {last_error}")


def start_ui_server(
    settings: Settings,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
) -> tuple[threading.Thread, Any, int, str]:
    """Start Uvicorn in a daemon thread and wait until /api/status responds."""
    import uvicorn

    from local_agent.web.app import create_app

    chosen = select_port(host, port)
    url = f"http://{host}:{chosen}"
    config = uvicorn.Config(
        create_app(settings),
        host=host,
        port=chosen,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="local-agent-ui", daemon=True)
    thread.start()
    wait_until_ready(url)
    return thread, server, chosen, url


def pywebview_available() -> bool:
    try:
        import webview  # noqa: F401
    except ImportError:
        return False
    return True


def open_desktop_window(url: str) -> bool:
    """Open a native pywebview window. Return False if pywebview is missing."""
    try:
        import webview
    except ImportError:
        LOGGER.warning(
            "pywebview is not installed; opening the default browser instead. "
            "Install the desktop extra with: pip install 'local-llm-agent[desktop]'"
        )
        return False
    webview.create_window(
        WINDOW_TITLE,
        url,
        width=WINDOW_WIDTH,
        height=WINDOW_HEIGHT,
        min_size=WINDOW_MIN_SIZE,
    )
    webview.start()
    return True


def _emit_status(message: str) -> None:
    """Write a status line when a console is attached (windowed .exe has none)."""
    LOGGER.info("%s", message)
    stream = sys.stdout
    if stream is None:
        return
    print(message, file=stream)


def launch_desktop(
    settings: Settings | None = None,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    open_browser_fallback: bool = True,
) -> str:
    """Start the UI server and open a native window, or the system browser."""
    runtime = settings or load_settings()
    if is_frozen():
        LOGGER.info("Running from a frozen bundle at %s", frozen_resource_root())
    _thread, server, chosen, url = start_ui_server(runtime, host=host, port=port)
    _emit_status(f"Local LLM Agent UI: {url}")
    _emit_status(f"Workspace: {runtime.workspace}")
    opened_native = open_desktop_window(url)
    if not opened_native:
        if open_browser_fallback:
            webbrowser.open(url)
        try:
            while _thread.is_alive() and not getattr(server, "should_exit", False):
                time.sleep(0.4)
        except KeyboardInterrupt:
            server.should_exit = True
    else:
        server.should_exit = True
    return url


def launch_from_cli(
    *,
    workspace: Path | None = None,
    provider: str | None = None,
    model: str | None = None,
    port: int = DEFAULT_PORT,
) -> str:
    settings = load_settings(provider=provider, model=model, workspace=workspace)
    return launch_desktop(settings, port=port)
