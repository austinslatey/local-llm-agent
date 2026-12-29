"""Copy, parse, generate, and enhance Reels photo-frame descriptions."""

from __future__ import annotations

import json
import re
from typing import Any

from local_agent.config import Settings
from local_agent.llm import LocalLLM, split_reasoning
from local_agent.reels.models import ReelFrameTextRequest, ReelPhotoFrame

_JSON_BLOCK = re.compile(r"(\{.*\}|\[.*\])", re.DOTALL)
_FRAME_HEADING = re.compile(
    r"^(?:#{1,3}\s*)?(?:photo\s+)?frame\s+(\d+)\b.*$",
    re.IGNORECASE | re.MULTILINE,
)
_FRAME_INLINE = re.compile(
    r"^\s*(?:#{1,3}\s*)?(?:photo\s+)?frame\s+(\d+)\s*[:.\-–]\s*(.+)$",
    re.IGNORECASE | re.MULTILINE,
)
_NUMBERED = re.compile(r"^\s*(\d+)[\.\:\)]\s+(.+)$", re.MULTILINE)
_DESCRIPTION_LINE = re.compile(
    r"^(?:description|caption|overlay(?:\s+text)?|photo\s+frame(?:\s+description)?)\s*:\s*(.+)$",
    re.IGNORECASE,
)
_META_LINE = re.compile(
    r"^(?:order|spoken|planner visual|motion|transition|captions|tone|duration|visual style|"
    r"frame count|hook|body|cta|return|reply with|paste this)\s*:",
    re.IGNORECASE,
)
_LLM_DISABLED = {"off", "none", "disabled"}
_PURPOSE_LABEL = {
    "scene": "photo-frame scene description",
    "caption": "short caption",
    "overlay": "on-screen overlay text",
}


def llm_disabled(llm_model: str | None) -> bool:
    return (llm_model or "auto").strip().lower() in _LLM_DISABLED


def format_photo_frames(
    frames: list[ReelPhotoFrame],
    *,
    tone: str | None = None,
    duration_seconds: int | None = None,
    visual_style: str | None = None,
    hook: str | None = None,
    body: str | None = None,
    cta: str | None = None,
) -> str:
    """Return a paste-ready prompt covering every photo frame."""
    ordered = sorted(frames, key=lambda item: item.index)
    lines = [
        "# Reels photo frames",
        "Paste this into an AI and ask it to generate better descriptions for every frame.",
        "Keep the Frame numbers and reply with one Description per frame.",
        "",
    ]
    if tone:
        lines.append(f"Tone: {tone.strip()}")
    if duration_seconds:
        lines.append(f"Duration: {int(duration_seconds)}s")
    if visual_style:
        lines.append(f"Visual style: {visual_style.strip()}")
    if hook:
        lines.append(f"Hook: {hook.strip()}")
    if body:
        lines.append(f"Body: {body.strip()}")
    if cta:
        lines.append(f"CTA: {cta.strip()}")
    lines.append(f"Frame count: {len(ordered)}")
    lines.append("")
    for frame in ordered:
        number = frame.index + 1
        role = "Hook" if frame.is_hook or frame.index == 0 else f"Beat {frame.index}"
        timing = _timing_label(frame)
        heading = f"## Frame {number} · {role}"
        if timing:
            heading = f"{heading} · {timing}"
        lines.append(heading)
        lines.append(f"Order: {number}")
        lines.append(f"Spoken: {frame.text}")
        lines.append(f"Description: {frame.description}")
        if frame.visual_prompt:
            lines.append(f"Planner visual: {frame.visual_prompt}")
        if frame.motion or frame.transition:
            motion = " · ".join(part for part in (frame.motion, frame.transition) if part)
            lines.append(f"Motion: {motion}")
        if frame.captions:
            lines.append(f"Captions: {frame.captions}")
        lines.append("")
    lines.extend(
        [
            "---",
            "Reply with one Description line per frame and keep the Frame numbers.",
        ]
    )
    return "\n".join(lines).strip() + "\n"


def parse_photo_frame_descriptions(text: str, frame_count: int) -> list[str]:
    """Parse pasted AI output into one description per frame."""
    if frame_count < 1:
        raise ValueError("Preview segments first so photo frames exist.")
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Paste the AI descriptions first.")
    cleaned = cleaned.split("\n---\n", 1)[0].strip()
    parsed = (
        _parse_json_descriptions(cleaned, frame_count)
        or _parse_headed_descriptions(cleaned, frame_count)
        or _parse_inline_descriptions(cleaned, frame_count)
        or _parse_numbered_descriptions(cleaned, frame_count)
        or _parse_line_descriptions(cleaned, frame_count)
    )
    if not parsed or not any(parsed):
        raise ValueError(
            "Could not find photo-frame descriptions. Use Frame numbers, a numbered list, or JSON."
        )
    return parsed


def generate_photo_frame_texts(
    request: ReelFrameTextRequest,
    settings: Settings,
    *,
    llm: LocalLLM | None = None,
) -> list[dict[str, Any]]:
    """Generate or enhance photo-frame text with the selected local LLM."""
    if llm_disabled(request.llm_model):
        raise ValueError("Turn on Local LLM (Prompt Enhancer) to generate photo-frame text.")
    targets = _target_frames(request)
    client = llm or LocalLLM(settings)
    response = client.complete(
        [
            {"role": "system", "content": _system_prompt(request)},
            {"role": "user", "content": _user_prompt(request, targets)},
        ]
    )
    content, _reasoning = split_reasoning(response.content, response.reasoning)
    descriptions = _descriptions_from_llm(content, targets)
    results: list[dict[str, Any]] = []
    for frame, description in zip(targets, descriptions, strict=True):
        text = description.strip()
        if not text:
            raise RuntimeError(f"The local LLM returned an empty description for frame {frame.index + 1}.")
        results.append({"index": frame.index, "description": text})
    return results


def _timing_label(frame: ReelPhotoFrame) -> str:
    if frame.start_sec is None or frame.end_sec is None:
        return ""
    return f"{float(frame.start_sec):.1f}–{float(frame.end_sec):.1f}s"


def _target_frames(request: ReelFrameTextRequest) -> list[ReelPhotoFrame]:
    frames = sorted(request.frames, key=lambda item: item.index)
    if request.frame_index is None:
        return frames
    return [frame for frame in frames if frame.index == request.frame_index]


def _system_prompt(request: ReelFrameTextRequest) -> str:
    purpose = _PURPOSE_LABEL[request.purpose]
    action = "Refine the existing text" if request.mode == "enhance" else "Write new text"
    return (
        f"You write {purpose}s for vertical 9:16 TikTok/Reels photo frames. "
        f"{action} for each requested frame. "
        "Match the spoken beat, keep the user's meaning, and stay concrete. "
        "Scene descriptions should include subject, setting, lighting, camera, and 9:16 composition. "
        "Captions and overlay text should stay short enough to read on a phone. "
        "Return ONLY JSON with key frames, an array of objects with index (0-based) and description."
    )


def _user_prompt(request: ReelFrameTextRequest, frames: list[ReelPhotoFrame]) -> str:
    payload = {
        "mode": request.mode,
        "purpose": request.purpose,
        "tone": request.tone,
        "visual_style": request.visual_style or "",
        "frames": [
            {
                "index": frame.index,
                "order": frame.index + 1,
                "spoken": frame.text,
                "existing_description": frame.description,
                "planner_visual": frame.visual_prompt,
                "timing": _timing_label(frame),
                "is_hook": frame.is_hook,
            }
            for frame in frames
        ],
    }
    instruction = (
        "Enhance the existing descriptions. If a frame has no description, write one from the spoken beat."
        if request.mode == "enhance"
        else "Generate a description for each frame. Improve any existing description instead of copying it."
    )
    return instruction + "\n" + json.dumps(payload, ensure_ascii=False, indent=2)


def _descriptions_from_llm(content: str, frames: list[ReelPhotoFrame]) -> list[str]:
    cleaned = (content or "").strip()
    if not cleaned:
        raise RuntimeError("The local LLM returned an empty photo-frame response.")
    highest = max(frame.index for frame in frames) + 1
    try:
        parsed = parse_photo_frame_descriptions(cleaned, highest)
        values = [parsed[frame.index] for frame in frames]
        if all(values):
            return values
    except ValueError:
        values = []
    if len(frames) == 1:
        return [_strip_wrapping(cleaned)]
    sequential = _parse_line_descriptions(cleaned, len(frames))
    if sequential and all(sequential):
        return sequential
    raise RuntimeError("The local LLM did not return one description per photo frame.")


def _parse_json_descriptions(text: str, frame_count: int) -> list[str] | None:
    payload = _load_json(text)
    if payload is None:
        return None
    items: list[Any]
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        raw = payload.get("frames", payload.get("descriptions", payload.get("photo_frames")))
        if isinstance(raw, list):
            items = raw
        elif all(str(index + 1) in payload or str(index) in payload for index in range(frame_count)):
            items = [payload.get(str(index + 1), payload.get(str(index), "")) for index in range(frame_count)]
        else:
            return None
    else:
        return None
    descriptions = [""] * frame_count
    filled = False
    for offset, item in enumerate(items):
        index, value = _json_item(item, offset)
        if index is None or index < 0 or index >= frame_count:
            continue
        if value:
            descriptions[index] = value
            filled = True
    return descriptions if filled else None


def _json_item(item: Any, offset: int) -> tuple[int | None, str]:
    if isinstance(item, str):
        return offset, item.strip()
    if not isinstance(item, dict):
        return None, ""
    index = offset
    if isinstance(item.get("index"), int):
        index = int(item["index"])
    elif isinstance(item.get("frame"), int):
        raw_frame = int(item["frame"])
        index = raw_frame - 1 if raw_frame >= 1 else raw_frame
    elif isinstance(item.get("order"), int):
        raw_order = int(item["order"])
        index = raw_order - 1 if raw_order >= 1 else raw_order
    value = (
        item.get("description")
        or item.get("text")
        or item.get("caption")
        or item.get("overlay")
        or item.get("prompt")
        or ""
    )
    return index, str(value).strip()


def _parse_headed_descriptions(text: str, frame_count: int) -> list[str] | None:
    matches = list(_FRAME_HEADING.finditer(text))
    if len(matches) < 1:
        return None
    descriptions = [""] * frame_count
    filled = False
    for index, match in enumerate(matches):
        number = int(match.group(1))
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        block = text[start:end]
        value = _description_from_block(block)
        slot = number - 1
        if 0 <= slot < frame_count and value and not descriptions[slot]:
            descriptions[slot] = value
            filled = True
    return descriptions if filled else None


def _parse_inline_descriptions(text: str, frame_count: int) -> list[str] | None:
    descriptions = [""] * frame_count
    filled = False
    for match in _FRAME_INLINE.finditer(text):
        slot = int(match.group(1)) - 1
        value = match.group(2).strip()
        if 0 <= slot < frame_count and value:
            descriptions[slot] = value
            filled = True
    return descriptions if filled else None


def _parse_numbered_descriptions(text: str, frame_count: int) -> list[str] | None:
    descriptions = [""] * frame_count
    filled = False
    for match in _NUMBERED.finditer(text):
        slot = int(match.group(1)) - 1
        value = match.group(2).strip()
        if 0 <= slot < frame_count and value:
            descriptions[slot] = value
            filled = True
    return descriptions if filled else None


def _parse_line_descriptions(text: str, frame_count: int) -> list[str] | None:
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]
    useful = [line for line in lines if not _META_LINE.match(line) and line != "---"]
    if len(useful) != frame_count:
        return None
    return useful


def _description_from_block(block: str) -> str:
    lines = [line.strip() for line in block.splitlines()]
    for line in lines:
        match = _DESCRIPTION_LINE.match(line)
        if match:
            return match.group(1).strip()
    collected: list[str] = []
    for line in lines:
        if not line or line == "---" or line.lower().startswith("reply with"):
            if collected:
                break
            continue
        if _META_LINE.match(line) or _FRAME_HEADING.match(line):
            continue
        collected.append(line)
    return " ".join(collected).strip()


def _load_json(text: str) -> Any | None:
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned).removesuffix("```").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = _JSON_BLOCK.search(cleaned)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None


def _strip_wrapping(text: str) -> str:
    cleaned = text.strip().strip('"').strip()
    if cleaned.lower().startswith("description:"):
        cleaned = cleaned.split(":", 1)[1].strip()
    return cleaned
