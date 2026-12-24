"""Runtime configuration for local OpenAI-compatible LLM servers."""

from __future__ import annotations

import os
from dataclasses import dataclass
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


def repo_root() -> Path:
    """Return the repository root (directory that contains pyproject.toml)."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd()


def load_env() -> None:
    """Load `.env` from the repo root, then the current working directory."""
    load_dotenv(repo_root() / ".env", override=False)
    load_dotenv(Path.cwd() / ".env", override=False)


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

    @property
    def traces_dir(self) -> Path:
        return self.runs_dir / "traces"

    @property
    def evals_dir(self) -> Path:
        return self.runs_dir / "evals"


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
    workspace_value = workspace or os.getenv("LOCAL_AGENT_WORKSPACE") or "examples/sample_workspace"
    mcp_value = mcp_config or os.getenv("LOCAL_AGENT_MCP_CONFIG") or "mcp_servers.json"
    runs_value = runs_dir or os.getenv("LOCAL_AGENT_RUNS_DIR") or "runs"
    steps = max_steps if max_steps is not None else int(os.getenv("LOCAL_AGENT_MAX_STEPS") or "12")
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
    )
