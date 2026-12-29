"""Pydantic models for the Reels Generator."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Tone = Literal["energetic", "educational", "storytelling", "bold", "calm"]
MusicMood = Literal["upbeat", "lofi", "cinematic", "hype", "none"]
VisualEngineName = Literal["auto", "comfyui", "kinetic"]
Motion = Literal["zoom_in", "zoom_out", "pan_left", "pan_right", "punch_zoom"]
Transition = Literal["cut", "fade", "wipeleft", "slideup"]
PlannerSource = Literal["local_llm", "heuristic"]
FrameTextMode = Literal["generate", "enhance"]
FrameTextPurpose = Literal["scene", "caption", "overlay"]
JobState = Literal[
    "queued",
    "planning",
    "voiceover",
    "visuals",
    "music",
    "rendering",
    "done",
    "error",
]


class CaptionChunk(BaseModel):
    text: str
    start_sec: float
    end_sec: float
    highlight_word: str = ""


class ReelLoraSpec(BaseModel):
    name: str = Field(..., min_length=1)
    strength_model: float = 0.8
    strength_clip: float = 0.8


class ReelReferenceImage(BaseModel):
    filename: str = "screenshot.png"
    data_url: str = Field(..., min_length=1)


class ReelRequest(BaseModel):
    script: str = ""
    hook: str | None = None
    body: str | None = None
    cta: str | None = None
    duration_seconds: int = Field(default=30, ge=15, le=45)
    tone: Tone = "energetic"
    voice: str = "auto"
    music_mood: MusicMood = "upbeat"
    visual_engine: VisualEngineName = "auto"
    hook_override: str | None = None
    comfyui_model: str | None = None
    comfyui_url: str | None = None
    comfyui_loras: list[ReelLoraSpec] = Field(default_factory=list)
    comfyui_clip: str | None = None
    comfyui_vae: str | None = None
    visual_denoise: float = Field(default=0.6, ge=0.05, le=1.0)
    visual_style: str | None = None
    reference_ids: list[str] = Field(default_factory=list)
    reference_images: list[ReelReferenceImage] = Field(default_factory=list)
    llm_model: str = "auto"
    frame_descriptions: list[str] = Field(default_factory=list)
    provider: str | None = None
    model: str | None = None
    base_url: str | None = None

    @field_validator("script")
    @classmethod
    def _strip_script(cls, value: str) -> str:
        return (value or "").strip()

    @field_validator("hook", "body", "cta", "hook_override", "visual_style", "comfyui_clip", "comfyui_vae", "comfyui_url")
    @classmethod
    def _blank_optional_to_none(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("llm_model")
    @classmethod
    def _normalize_llm_model(cls, value: str) -> str:
        cleaned = (value or "auto").strip()
        return cleaned or "auto"

    @field_validator("frame_descriptions")
    @classmethod
    def _clean_frame_descriptions(cls, value: list[str]) -> list[str]:
        return [(item or "").strip() for item in (value or [])]

    @model_validator(mode="after")
    def _assemble_script_from_sections(self) -> ReelRequest:
        sections = [part for part in (self.hook, self.body, self.cta) if part]
        if sections:
            self.script = "\n".join(sections)
            if self.hook:
                self.hook_override = self.hook
        if not self.script:
            raise ValueError("Enter a hook, body, CTA, or script.")
        return self


class ReelSegment(BaseModel):
    index: int
    text: str
    start_sec: float
    end_sec: float
    is_hook: bool
    visual_prompt: str
    motion: Motion
    transition: Transition
    caption_chunks: list[CaptionChunk] = Field(default_factory=list)


class ReelPlan(BaseModel):
    hook_text: str
    target_duration: int
    tone: str
    segments: list[ReelSegment]
    planner_source: PlannerSource


class ReelJobStatus(BaseModel):
    job_id: str
    status: JobState
    progress: int = Field(ge=0, le=100)
    stage_message: str
    created_at: str
    duration_seconds: int
    tone: str
    music_mood: str
    visual_engine_used: str = ""
    tts_engine_used: str = ""
    plan: ReelPlan | None = None
    video_url: str | None = None
    download_url: str | None = None
    file_size_bytes: int | None = None
    error: str | None = None
    note: str | None = None


class EngineInfo(BaseModel):
    id: str
    name: str
    local: bool
    available: bool
    note: str = ""


class VoiceInfo(BaseModel):
    id: str
    name: str
    engine: str
    local: bool


class ReelPhotoFrame(BaseModel):
    index: int = Field(..., ge=0)
    text: str = ""
    description: str = ""
    start_sec: float | None = None
    end_sec: float | None = None
    visual_prompt: str = ""
    motion: str = ""
    transition: str = ""
    is_hook: bool = False
    captions: str = ""

    @field_validator(
        "text",
        "description",
        "visual_prompt",
        "motion",
        "transition",
        "captions",
    )
    @classmethod
    def _strip_frame_text(cls, value: str) -> str:
        return (value or "").strip()


class ReelFrameExportRequest(BaseModel):
    frames: list[ReelPhotoFrame] = Field(..., min_length=1)
    tone: str | None = None
    duration_seconds: int | None = None
    visual_style: str | None = None
    hook: str | None = None
    body: str | None = None
    cta: str | None = None


class ReelFrameTextRequest(BaseModel):
    frames: list[ReelPhotoFrame] = Field(..., min_length=1)
    mode: FrameTextMode = "generate"
    purpose: FrameTextPurpose = "scene"
    frame_index: int | None = Field(default=None, ge=0)
    tone: Tone = "energetic"
    visual_style: str | None = None
    llm_model: str = "auto"
    provider: str | None = None
    model: str | None = None
    base_url: str | None = None

    @field_validator("llm_model")
    @classmethod
    def _normalize_llm_model(cls, value: str) -> str:
        cleaned = (value or "auto").strip()
        return cleaned or "auto"

    @field_validator("visual_style")
    @classmethod
    def _blank_style_to_none(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def _frame_index_in_range(self) -> ReelFrameTextRequest:
        if self.frame_index is None:
            return self
        if not any(frame.index == self.frame_index for frame in self.frames):
            raise ValueError("frame_index must match one of the photo frames.")
        return self


class ReelFramePasteRequest(BaseModel):
    text: str = Field(..., min_length=1)
    frame_count: int = Field(..., ge=1)

    @field_validator("text")
    @classmethod
    def _strip_paste(cls, value: str) -> str:
        cleaned = (value or "").strip()
        if not cleaned:
            raise ValueError("Paste the AI descriptions first.")
        return cleaned


class ReelCapabilities(BaseModel):
    ffmpeg_available: bool
    ffmpeg_path: str | None = None
    tts_engines: list[EngineInfo]
    visual_engines: list[EngineInfo]
    llm_available: bool
    llm_models: list[str] = Field(default_factory=list)
    voices: list[VoiceInfo] = Field(default_factory=list)
    ffmpeg_hint: str | None = None
    tts_note: str | None = None
    comfyui: dict[str, Any] | None = None
