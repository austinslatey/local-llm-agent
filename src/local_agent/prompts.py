"""Load versioned system prompts so iterations are easy to diff and eval."""

from __future__ import annotations

from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


def prompt_path(version: str) -> Path:
    safe = version.strip().lower().removeprefix("system_").removesuffix(".md")
    if not safe or any(part in safe for part in ("/", "\\", "..")):
        raise ValueError(f"Invalid prompt version: {version!r}")
    return PROMPTS_DIR / f"system_{safe}.md"


def load_system_prompt(version: str = "v1") -> str:
    path = prompt_path(version)
    if not path.is_file():
        available = sorted(p.stem.removeprefix("system_") for p in PROMPTS_DIR.glob("system_*.md"))
        raise FileNotFoundError(
            f"Prompt version {version!r} not found at {path}. Available: {available or ['(none)']}"
        )
    return path.read_text(encoding="utf-8").strip()


def list_prompt_versions() -> list[str]:
    return sorted(p.stem.removeprefix("system_") for p in PROMPTS_DIR.glob("system_*.md"))
