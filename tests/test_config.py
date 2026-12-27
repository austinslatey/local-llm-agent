"""Provider presets and settings resolution."""

from pathlib import Path

from local_agent.config import ensure_writable_workspace, load_settings, resolve_base_url


def test_provider_presets() -> None:
    assert resolve_base_url("ollama", None) == "http://localhost:11434/v1"
    assert resolve_base_url("lmstudio", None) == "http://localhost:1234/v1"
    assert resolve_base_url("custom", "http://localhost:8080") == "http://localhost:8080/v1"


def test_load_settings_overrides() -> None:
    settings = load_settings(provider="lmstudio", model="qwen", workspace="examples/sample_workspace")
    assert settings.provider == "lmstudio"
    assert settings.model == "qwen"
    assert settings.base_url.endswith("/v1")
    assert settings.workspace.name == "sample_workspace"


def test_live_workspace_is_empty(tmp_path: Path) -> None:
    workspace = ensure_writable_workspace(tmp_path / "desktop-workspace")
    assert (workspace / "inbox").is_dir()
    assert (workspace / "notes").is_dir()
    assert (workspace / "tasks.json").is_file()
    assert list((workspace / "inbox").iterdir()) == []
    assert "project-atlas" not in (workspace / "tasks.json").read_text(encoding="utf-8")
