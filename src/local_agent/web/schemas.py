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
    history: list[dict[str, str]] = Field(default_factory=list)
    context_window: int | None = None
    compact_at_tokens: int | None = None


class ContextUsageRequest(BaseModel):
    history: list[dict[str, str]] = Field(default_factory=list)
    prompt: str = ""
    context_window: int | None = None
    compact_at_tokens: int | None = None
    provider: str | None = None
    model: str | None = None
    base_url: str | None = None


class GoogleClientRequest(BaseModel):
    client_id: str = Field(..., min_length=1)
    client_secret: str | None = None


class ImapAccountRequest(BaseModel):
    user: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)
    host: str | None = None
    port: int | None = None
    folder: str | None = None
    ssl: bool = True


class PullModelRequest(BaseModel):
    model: str = Field(..., min_length=1)


class PiperVoiceInstallRequest(BaseModel):
    voice_id: str = Field(..., min_length=1)


class TaskCreateRequest(BaseModel):
    title: str = Field(..., min_length=1)
    priority: str = "medium"
    tags: list[str] = Field(default_factory=list)
    due: str | None = None
    notes: str | None = None


class EvalRunRequest(BaseModel):
    mock: bool = False
    tag: str | None = None
    limit: int | None = None
    provider: str | None = None
    model: str | None = None
    base_url: str | None = None
    llm_judge: bool = False


class WorkspaceClearRequest(BaseModel):
    section: str = Field(..., min_length=1)


class ComfyLoraSpec(BaseModel):
    name: str = Field(..., min_length=1)
    strength_model: float = 0.8
    strength_clip: float = 0.8


class ComfyUploadRequest(BaseModel):
    filename: str = "upload.png"
    data_url: str = Field(..., min_length=1)
    comfyui_url: str | None = None


class ReelReferenceUploadRequest(BaseModel):
    filename: str = "screenshot.png"
    data_url: str = Field(..., min_length=1)


class ComfyGenerateRequest(BaseModel):
    prompt: str = ""
    negative_prompt: str = ""
    model: str = ""
    model_type: str = "checkpoint"
    loras: list[ComfyLoraSpec] = Field(default_factory=list)
    source_image: str | None = None
    quality: str = "standard"
    aspect: str = "1:1"
    batch_size: int = Field(1, ge=1, le=4)
    steps: int | None = None
    cfg: float | None = None
    denoise: float | None = None
    sampler_name: str | None = None
    scheduler: str | None = None
    seed: int | None = None
    custom_workflow_json: str | dict[str, Any] | None = None
    comfyui_url: str | None = None
    vae: str | None = None
    clip: str | None = None


class ComfyEnhanceRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    editing: bool = False
    provider: str | None = None
    model: str | None = None
    base_url: str | None = None


class ComfyConfigRequest(BaseModel):
    comfyui_dir: str | None = None
    comfyui_models_dir: str | None = None
    comfyui_url: str | None = None
    comfyui_extra_args: str | list[str] | None = None


class MemoryWriteRequest(BaseModel):
    content: str = Field(..., min_length=1)
    kind: str = "fact"
    tags: str = ""


class ScheduleRequest(BaseModel):
    request: str = Field(..., min_length=1)


class SubagentSpawnRequest(BaseModel):
    task: str = Field(..., min_length=1)
    backend: str = "local"


class SubagentScriptRequest(BaseModel):
    filename: str = "job.py"
    source: str = Field(..., min_length=1)
    args: list[str] = Field(default_factory=list)


class SandboxRunRequest(BaseModel):
    command: list[str] = Field(..., min_length=1)
    backend: str = "local"
    timeout_seconds: float = 30.0


class BackupRestoreRequest(BaseModel):
    path: str = Field(..., min_length=1)
    data_dir: str | None = None


class ConnectorMessageRequest(BaseModel):
    text: str = Field(..., min_length=1)
    connector: str = "dashboard"
    chat_id: str = "ui"


class ComfyLaunchRequest(BaseModel):
    comfyui_dir: str | None = None
    comfyui_models_dir: str | None = None
    extra_args: str | list[str] | None = None
    wait_seconds: float | None = None
