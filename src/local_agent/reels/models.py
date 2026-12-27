"""Pydantic models for the Reels Generator."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

Tone = Literal["energetic", "educational", "storytelling", "bold", "calm"]
MusicMood = Literal["upbeat", "lofi", "cinematic", "hype", "none"]
VisualEngineName = Literal["auto", "comfyui", "kinetic"]
Motion = Literal["zoom_in", "zoom_out", "pan_left", "pan_right", "punch_zoom"]
Transition = Literal["cut", "fade", "wipeleft", "slideup"]
PlannerSource = Literal["local_llm", "heuristic"]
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


class ReelRequest(BaseModel):
    script: str = Field(..., min_length=1)
    duration_seconds: int = Field(default=30, ge=15, le=45)
    tone: Tone = "energetic"
    voice: str = "auto"
    music_mood: MusicMood = "upbeat"
    visual_engine: VisualEngineName = "auto"
    hook_override: str | None = None
    comfyui_model: str | None = None
    provider: str | None = None
    model: str | None = None
    base_url: str | None = None

    @field_validator("script")
    @classmethod
    def _script_not_blank(cls, value: str) -> str:
        cleaned = (value or "").strip()
        if not cleaned:
            raise ValueError("Script must not be empty.")
        return cleaned

    @field_validator("hook_override")
    @classmethod
    def _blank_hook_to_none(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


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


class ReelCapabilities(BaseModel):
    ffmpeg_available: bool
    ffmpeg_path: str | None = None
    tts_engines: list[EngineInfo]
    visual_engines: list[EngineInfo]
    llm_available: bool
    voices: list[VoiceInfo] = Field(default_factory=list)
    ffmpeg_hint: str | None = None
    tts_note: str | None = None
