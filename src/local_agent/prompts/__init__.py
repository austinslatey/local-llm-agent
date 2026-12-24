"""Load versioned system prompts so iterations are easy to diff and eval."""

from __future__ import annotations

from pathlib import Path

from local_agent.config import bundled_prompts_dir


def prompts_dir() -> Path:
    return bundled_prompts_dir()


def prompt_path(version: str) -> Path:
    safe = version.strip().lower().removeprefix("system_").removesuffix(".md")
    if not safe or any(part in safe for part in ("/", "\\", "..")):
        raise ValueError(f"Invalid prompt version: {version!r}")
    return prompts_dir() / f"system_{safe}.md"


def load_system_prompt(version: str = "v1") -> str:
    path = prompt_path(version)
    directory = prompts_dir()
    if not path.is_file():
        available = sorted(p.stem.removeprefix("system_") for p in directory.glob("system_*.md"))
        raise FileNotFoundError(
            f"Prompt version {version!r} not found at {path}. Available: {available or ['(none)']}"
        )
    return path.read_text(encoding="utf-8").strip()


def list_prompt_versions() -> list[str]:
    return sorted(p.stem.removeprefix("system_") for p in prompts_dir().glob("system_*.md"))
