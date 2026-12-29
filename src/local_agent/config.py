"""Runtime configuration for local OpenAI-compatible LLM servers."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROVIDER_PRESETS: dict[str, str] = {
    "ollama": "http://localhost:11434/v1",
    "lmstudio": "http://localhost:1234/v1",
}

DEFAULT_MODELS: dict[str, str] = {
    "ollama": "qwen2.5:7b",
    "lmstudio": "local-model",
    "custom": "local-model",
}


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller (or similar) bundle."""
    return bool(getattr(sys, "frozen", False))


def resource_root() -> Path:
    """Return the directory that holds bundled read-only assets."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    return repo_root()


def repo_root() -> Path:
    """Return the repository root, or the PyInstaller extract dir when frozen."""
    if is_frozen():
        return resource_root()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd()


def user_data_dir() -> Path:
    """Writable per-user directory for a frozen desktop install."""
    override = (os.environ.get("LOCAL_AGENT_DATA_DIR") or "").strip()
    if override:
        path = Path(override).expanduser()
        path.mkdir(parents=True, exist_ok=True)
        return path
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
    path = base / "LocalLLMAgent"
    path.mkdir(parents=True, exist_ok=True)
    return path


def bundled_sample_workspace() -> Path:
    return resource_root() / "examples" / "sample_workspace"


def bundled_dataset_path() -> Path:
    return resource_root() / "evals" / "dataset.jsonl"


def bundled_static_dir() -> Path:
    frozen = resource_root() / "local_agent" / "web" / "static"
    if frozen.is_dir():
        return frozen
    source = Path(__file__).resolve().parent / "web" / "static"
    if source.is_dir():
        return source
    return repo_root() / "src" / "local_agent" / "web" / "static"


def bundled_prompts_dir() -> Path:
    frozen = resource_root() / "local_agent" / "prompts"
    if frozen.is_dir():
        return frozen
    source = Path(__file__).resolve().parent / "prompts"
    if source.is_dir():
        return source
    return repo_root() / "src" / "local_agent" / "prompts"


def ensure_writable_workspace(destination: Path | None = None) -> Path:
    """Create a clean writable workspace for the live desktop app.

    Sample files stay in ``examples/sample_workspace`` for tests and mock evals.
    """
    target = destination or (user_data_dir() / "workspace")
    target.mkdir(parents=True, exist_ok=True)
    (target / "inbox").mkdir(exist_ok=True)
    (target / "notes").mkdir(exist_ok=True)
    tasks_path = target / "tasks.json"
    if not tasks_path.exists():
        tasks_path.write_text('{"tasks": []}\n', encoding="utf-8")
    return target.resolve()


def load_env() -> None:
    """Load `.env` from the repo root, the working directory, then the user data dir."""
    load_dotenv(repo_root() / ".env", override=False)
    load_dotenv(Path.cwd() / ".env", override=False)
    if is_frozen():
        load_dotenv(user_data_dir() / ".env", override=False)


def resolve_path(value: str | Path, *, base: Path | None = None) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (base or repo_root()) / path
    return path.resolve()


@dataclass(slots=True)
class Settings:
    provider: str
    model: str
    base_url: str
    api_key: str
    workspace: Path
    max_steps: int
    mcp_config: Path
    prompt_version: str
    runs_dir: Path
    timeout_seconds: float = 120.0
    live_mailbox: bool = False
    context_window: int = 8192
    compact_at_tokens: int | None = None
    data_dir: Path = field(default_factory=lambda: Path("."))

    @property
    def traces_dir(self) -> Path:
        return self.runs_dir / "traces"

    @property
    def evals_dir(self) -> Path:
        return self.runs_dir / "evals"

    @property
    def images_dir(self) -> Path:
        return self.runs_dir / "images"


def _normalize_base_url(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    if cleaned.endswith("/v1"):
        return cleaned
    return f"{cleaned}/v1"


def resolve_base_url(provider: str, base_url: str | None) -> str:
    if base_url:
        return _normalize_base_url(base_url)
    preset = PROVIDER_PRESETS.get(provider)
    if preset:
        return preset
    raise ValueError(
        "Custom providers require --base-url or LOCAL_AGENT_BASE_URL "
        "(example: http://localhost:8080/v1)."
    )


def load_settings(
    *,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    workspace: str | Path | None = None,
    max_steps: int | None = None,
    mcp_config: str | Path | None = None,
    prompt_version: str | None = None,
    runs_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    live: bool = False,
    live_mailbox: bool | None = None,
    context_window: int | None = None,
    compact_at_tokens: int | None = None,
) -> Settings:
    load_env()
    resolved_provider = (provider or os.getenv("LOCAL_AGENT_PROVIDER") or "ollama").strip().lower()
    resolved_base = resolve_base_url(
        resolved_provider,
        base_url or os.getenv("LOCAL_AGENT_BASE_URL") or None,
    )
    resolved_model = (
        model
        or os.getenv("LOCAL_AGENT_MODEL")
        or DEFAULT_MODELS.get(resolved_provider, "local-model")
    )
    live_mode = live or is_frozen()
    if workspace is not None:
        workspace_value: str | Path = workspace
    elif os.getenv("LOCAL_AGENT_WORKSPACE"):
        workspace_value = os.getenv("LOCAL_AGENT_WORKSPACE") or "examples/sample_workspace"
    elif live_mode:
        workspace_value = ensure_writable_workspace()
    else:
        workspace_value = "examples/sample_workspace"
    mcp_value = mcp_config or os.getenv("LOCAL_AGENT_MCP_CONFIG") or "mcp_servers.json"
    if runs_dir is not None:
        runs_value: str | Path = runs_dir
    elif os.getenv("LOCAL_AGENT_RUNS_DIR"):
        runs_value = os.getenv("LOCAL_AGENT_RUNS_DIR") or "runs"
    elif is_frozen():
        runs_value = user_data_dir() / "runs"
    else:
        runs_value = "runs"
    steps = max_steps if max_steps is not None else int(os.getenv("LOCAL_AGENT_MAX_STEPS") or "12")
    if data_dir is not None:
        data_value: str | Path = data_dir
    elif os.getenv("LOCAL_AGENT_DATA_DIR"):
        data_value = os.getenv("LOCAL_AGENT_DATA_DIR") or user_data_dir()
    else:
        data_value = user_data_dir()
    resolved_data = Path(data_value).expanduser()
    resolved_data.mkdir(parents=True, exist_ok=True)
    return Settings(
        provider=resolved_provider,
        model=resolved_model,
        base_url=resolved_base,
        api_key=api_key or os.getenv("LOCAL_AGENT_API_KEY") or "local-llm",
        workspace=resolve_path(workspace_value),
        max_steps=max(1, steps),
        mcp_config=resolve_path(mcp_value),
        prompt_version=prompt_version or os.getenv("LOCAL_AGENT_PROMPT_VERSION") or "v1",
        runs_dir=resolve_path(runs_value),
        live_mailbox=live_mode if live_mailbox is None else live_mailbox,
        context_window=max(1024, int(context_window or os.getenv("LOCAL_AGENT_CONTEXT_WINDOW") or 8192)),
        compact_at_tokens=compact_at_tokens,
        data_dir=resolved_data.resolve(),
    )
