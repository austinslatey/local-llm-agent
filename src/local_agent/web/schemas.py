"""Request and response models for the local web API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class RunRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    provider: str | None = None
    model: str | None = None
    base_url: str | None = None
    dry_run: bool = False
    mock: bool = False
    max_steps: int | None = None
    history: list[dict[str, Any]] | None = None


class TaskCreateRequest(BaseModel):
    title: str = Field(..., min_length=1)
    priority: str = "medium"
    tags: list[str] = Field(default_factory=list)
    due: str | None = None
    notes: str | None = None


class EvalRunRequest(BaseModel):
    mock: bool = True
    tag: str | None = None
    limit: int | None = None
    provider: str | None = None
    model: str | None = None
    base_url: str | None = None
    llm_judge: bool = False
