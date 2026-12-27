"""Turn a free-form script into timed 9:16 reel segments."""

from __future__ import annotations

import json
import math
import re
from typing import Any

import httpx

from local_agent.config import Settings
from local_agent.reels.models import CaptionChunk, ReelPlan, ReelRequest, ReelSegment

HOOK_MIN = 2.0
HOOK_MAX = 3.0
HOOK_DEFAULT = 2.5
SEGMENT_MIN = 2.5
SEGMENT_MAX = 4.5
SEGMENT_TARGET = 3.3
LLM_TIMEOUT = httpx.Timeout(connect=2.0, read=8.0, write=5.0, pool=2.0)
MOTIONS = ("zoom_in", "punch_zoom", "pan_left", "zoom_out", "pan_right")
TRANSITIONS = ("cut", "fade", "wipeleft", "slideup")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_CLAUSE_SPLIT = re.compile(r"\s*(?:;|:|—|--|,)\s+")
_WORD = re.compile(r"[A-Za-z0-9']+")
_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def plan_reel(request: ReelRequest, settings: Settings | None = None) -> ReelPlan:
    """Build a timed plan, preferring a local LLM and falling back to heuristics."""
    llm_plan = _plan_with_llm(request, settings) if settings is not None else None
    if llm_plan is not None:
        return llm_plan
    return plan_reel_heuristic(request)


def plan_reel_heuristic(request: ReelRequest) -> ReelPlan:
    """Deterministic sentence/clause planner used when no local LLM is reachable."""
    hook = _hook_text(request)
    body = _body_text(request.script, hook)
    units = _split_units(body) or _split_units(request.script) or [request.script.strip()]
    hook_duration = _hook_duration(request.duration_seconds)
    remaining = max(0.0, float(request.duration_seconds) - hook_duration)
    body_count = _segment_count(remaining)
    body_texts = _fit_units(units, body_count)
    durations = [hook_duration, *_spread_durations(remaining, body_count)]
    texts = [hook, *body_texts]
    return _assemble_plan(
        request,
        hook_text=hook,
        texts=texts,
        durations=durations,
        visual_prompts=[_visual_prompt(text, request.tone, index == 0) for index, text in enumerate(texts)],
        planner_source="heuristic",
    )


def realign_plan_to_audio(plan: ReelPlan, segment_durations: list[float], target_duration: float) -> ReelPlan:
    """Rebuild segment and caption timestamps from measured voiceover durations."""
    if len(segment_durations) != len(plan.segments):
        raise ValueError("Audio duration count must match the number of segments.")
    scaled = _normalize_durations(segment_durations, target_duration)
    cursor = 0.0
    segments: list[ReelSegment] = []
    for segment, duration in zip(plan.segments, scaled, strict=True):
        start = round(cursor, 3)
        end = round(cursor + duration, 3)
        chunks = build_caption_chunks(segment.text, start, end)
        segments.append(
            segment.model_copy(
                update={
                    "start_sec": start,
                    "end_sec": end,
                    "caption_chunks": chunks,
                }
            )
        )
        cursor = end
    if segments:
        last = segments[-1]
        segments[-1] = last.model_copy(
            update={
                "end_sec": round(float(target_duration), 3),
                "caption_chunks": build_caption_chunks(last.text, last.start_sec, float(target_duration)),
            }
        )
    return plan.model_copy(update={"segments": segments, "target_duration": int(round(target_duration))})


def build_caption_chunks(text: str, start_sec: float, end_sec: float) -> list[CaptionChunk]:
    """Group words into 2–4 word TikTok-style caption chunks."""
    words = [part for part in re.split(r"\s+", (text or "").strip()) if part]
    if not words:
        return []
    groups: list[list[str]] = []
    index = 0
    while index < len(words):
        remaining = len(words) - index
        if remaining <= 4:
            take = remaining if remaining != 1 or not groups else 1
            if remaining == 1 and groups and len(groups[-1]) < 4:
                groups[-1].append(words[index])
                break
            groups.append(words[index : index + take])
            break
        take = 3 if remaining % 3 != 1 else 4
        take = min(4, max(2, take))
        groups.append(words[index : index + take])
        index += take
    duration = max(0.05, end_sec - start_sec)
    total_words = sum(len(group) for group in groups) or 1
    cursor = start_sec
    chunks: list[CaptionChunk] = []
    for group_index, group in enumerate(groups):
        share = duration * (len(group) / total_words)
        chunk_end = end_sec if group_index == len(groups) - 1 else min(end_sec, cursor + share)
        highlight = max(group, key=len)
        chunks.append(
            CaptionChunk(
                text=" ".join(group),
                start_sec=round(cursor, 3),
                end_sec=round(chunk_end, 3),
                highlight_word=highlight.strip(".,!?;:"),
            )
        )
        cursor = chunk_end
    return chunks


def _plan_with_llm(request: ReelRequest, settings: Settings) -> ReelPlan | None:
    payload = _llm_complete(settings, request)
    if not payload:
        return None
    try:
        parsed = _extract_json(payload)
        hook = str(parsed.get("hook_text") or "").strip() or _hook_text(request)
        raw_segments = parsed.get("segments")
        if not isinstance(raw_segments, list) or not raw_segments:
            return None
        texts: list[str] = [hook]
        prompts: list[str] = [_visual_prompt(hook, request.tone, True)]
        hinted: list[float] = []
        for item in raw_segments:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            if text.lower() == hook.lower() and len(texts) == 1:
                prompt = str(item.get("visual_prompt") or "").strip()
                if prompt:
                    prompts[0] = prompt
                continue
            texts.append(text)
            prompts.append(str(item.get("visual_prompt") or "").strip() or _visual_prompt(text, request.tone, False))
            duration = item.get("duration_sec")
            if isinstance(duration, int | float) and duration > 0:
                hinted.append(float(duration))
        if len(texts) < 2:
            return None
        hook_duration = _hook_duration(request.duration_seconds)
        remaining = max(0.0, float(request.duration_seconds) - hook_duration)
        body_count = len(texts) - 1
        if hinted and len(hinted) == body_count:
            body_durations = _normalize_durations(hinted, remaining)
            body_durations = _clamp_and_renormalize(body_durations, remaining)
        else:
            target_count = _segment_count(remaining)
            if body_count != target_count:
                texts = [hook, *_fit_units(texts[1:], target_count)]
                prompts = [prompts[0], *_fit_units(prompts[1:] or texts[1:], target_count)]
                body_count = target_count
            body_durations = _spread_durations(remaining, body_count)
        return _assemble_plan(
            request,
            hook_text=hook,
            texts=texts,
            durations=[hook_duration, *body_durations],
            visual_prompts=prompts,
            planner_source="local_llm",
        )
    except (TypeError, ValueError, KeyError, json.JSONDecodeError):
        return None


def _llm_complete(settings: Settings, request: ReelRequest) -> str | None:
    instruction = (
        "You plan short vertical TikTok/Reels videos. Return ONLY JSON with keys "
        "hook_text (string) and segments (array). Each segment has text, visual_prompt, "
        "and duration_sec. The first 2-3 seconds must be a punchy hook. Remaining "
        f"segments should be fast 2.5-4.5s beats that fill exactly {request.duration_seconds} "
        f"seconds. Tone: {request.tone}. Visual prompts should describe a 9:16 cinematic shot."
    )
    body = {
        "model": settings.model,
        "temperature": 0.3,
        "messages": [
            {"role": "system", "content": instruction},
            {
                "role": "user",
                "content": (
                    f"Duration: {request.duration_seconds}s\n"
                    f"Hook override: {request.hook_override or ''}\n"
                    f"Script:\n{request.script}"
                ),
            },
        ],
    }
    url = settings.base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {settings.api_key}"}
    try:
        with httpx.Client(timeout=LLM_TIMEOUT) as client:
            response = client.post(url, json=body, headers=headers)
            response.raise_for_status()
            data = response.json()
    except (httpx.HTTPError, ValueError, TypeError):
        return None
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    return str(content or "")


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned).removesuffix("```").strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = _JSON_BLOCK.search(cleaned)
    if not match:
        raise ValueError("No JSON object in LLM response.")
    parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("LLM JSON was not an object.")
    return parsed


def _assemble_plan(
    request: ReelRequest,
    *,
    hook_text: str,
    texts: list[str],
    durations: list[float],
    visual_prompts: list[str],
    planner_source: str,
) -> ReelPlan:
    durations = _normalize_durations(durations, float(request.duration_seconds))
    cursor = 0.0
    segments: list[ReelSegment] = []
    for index, (text, duration) in enumerate(zip(texts, durations, strict=True)):
        start = round(cursor, 3)
        end = round(float(request.duration_seconds) if index == len(texts) - 1 else cursor + duration, 3)
        prompt = visual_prompts[index] if index < len(visual_prompts) else _visual_prompt(text, request.tone, index == 0)
        segments.append(
            ReelSegment(
                index=index,
                text=text,
                start_sec=start,
                end_sec=end,
                is_hook=index == 0,
                visual_prompt=prompt,
                motion=MOTIONS[index % len(MOTIONS)],  # type: ignore[arg-type]
                transition="cut" if index == 0 else TRANSITIONS[index % len(TRANSITIONS)],  # type: ignore[arg-type]
                caption_chunks=build_caption_chunks(text, start, end),
            )
        )
        cursor = end
    return ReelPlan(
        hook_text=hook_text,
        target_duration=request.duration_seconds,
        tone=request.tone,
        segments=segments,
        planner_source=planner_source,  # type: ignore[arg-type]
    )


def _hook_text(request: ReelRequest) -> str:
    if request.hook_override:
        return _punchify(request.hook_override)
    units = _split_units(request.script)
    seed = units[0] if units else request.script.strip()
    return _punchify(seed)


def _body_text(script: str, hook: str) -> str:
    stripped = script.strip()
    if stripped.lower().startswith(hook.lower()):
        return stripped[len(hook) :].strip(" \n-:")
    units = _split_units(stripped)
    if units and _punchify(units[0]).lower() == hook.lower():
        return " ".join(units[1:]).strip()
    return stripped


def _punchify(text: str) -> str:
    words = [part for part in re.split(r"\s+", text.strip()) if part]
    if not words:
        return "Wait — watch this."
    clipped = words[:12]
    hook = " ".join(clipped).strip(" .,")
    if hook[-1:] not in {"!", "?", "."}:
        hook = f"{hook}."
    return hook[0].upper() + hook[1:] if hook else "Wait — watch this."


def _split_units(text: str) -> list[str]:
    chunks: list[str] = []
    for sentence in _SENTENCE_SPLIT.split(text or ""):
        sentence = sentence.strip()
        if not sentence:
            continue
        clauses = [part.strip() for part in _CLAUSE_SPLIT.split(sentence) if part.strip()]
        if len(clauses) > 1 and len(_WORD.findall(sentence)) > 14:
            chunks.extend(clauses)
        else:
            chunks.append(sentence)
    return chunks


def _fit_units(units: list[str], count: int) -> list[str]:
    cleaned = [item.strip() for item in units if item and item.strip()]
    if count <= 0:
        return []
    if not cleaned:
        cleaned = ["Keep watching."]
    if len(cleaned) == count:
        return cleaned
    if len(cleaned) > count:
        buckets = [[] for _ in range(count)]
        for index, unit in enumerate(cleaned):
            buckets[min(count - 1, int(index * count / len(cleaned)))].append(unit)
        return [" ".join(bucket).strip() or cleaned[min(index, len(cleaned) - 1)] for index, bucket in enumerate(buckets)]
    words = _WORD.findall(" ".join(cleaned)) or cleaned
    if len(words) < count:
        words = (words * ((count // max(1, len(words))) + 1))[:count]
    size = max(1, math.ceil(len(words) / count))
    fitted = [" ".join(words[index : index + size]).strip() for index in range(0, len(words), size)]
    while len(fitted) < count:
        fitted.append(fitted[-1])
    return fitted[:count]


def _hook_duration(total: int) -> float:
    if total <= 15:
        return 2.4
    if total >= 45:
        return 2.8
    return HOOK_DEFAULT


def _segment_count(remaining: float) -> int:
    if remaining <= 0:
        return 1
    minimum = max(1, math.ceil(remaining / SEGMENT_MAX))
    maximum = max(minimum, math.floor(remaining / SEGMENT_MIN) or 1)
    ideal = max(minimum, min(maximum, round(remaining / SEGMENT_TARGET)))
    return max(1, ideal)


def _spread_durations(total: float, count: int) -> list[float]:
    if count <= 0:
        return []
    raw = [total / count] * count
    return _normalize_durations(raw, total)


def _normalize_durations(values: list[float], total: float) -> list[float]:
    if not values:
        return []
    cleaned = [max(0.05, float(value)) for value in values]
    scale = total / sum(cleaned)
    scaled = [round(value * scale, 3) for value in cleaned]
    drift = round(total - sum(scaled), 3)
    scaled[-1] = round(scaled[-1] + drift, 3)
    return scaled


def _clamp_and_renormalize(values: list[float], total: float) -> list[float]:
    if not values:
        return _spread_durations(total, _segment_count(total))
    clamped = [min(SEGMENT_MAX, max(SEGMENT_MIN, value)) for value in values]
    return _normalize_durations(clamped, total)


def _visual_prompt(text: str, tone: str, is_hook: bool) -> str:
    framing = "extreme close-up hook shot" if is_hook else "dynamic vertical b-roll"
    return f"{tone} {framing}, cinematic lighting, 9:16, illustrating: {text[:180]}"
