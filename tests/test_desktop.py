"""Desktop launcher, frozen resource paths, and landing-page modal checks."""

from __future__ import annotations

import socket
import sys
from pathlib import Path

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
