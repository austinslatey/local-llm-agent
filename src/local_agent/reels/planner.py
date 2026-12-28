"""Turn a free-form script into timed 9:16 reel segments."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from local_agent.config import Settings
from local_agent.reels.models import CaptionChunk, ReelPlan, ReelRequest, ReelSegment

HOOK_MIN = 2.5
HOOK_MAX = 4.5
LONG_SENTENCE_WORDS = 18
MIN_CLAUSE_WORDS = 5
LLM_TIMEOUT = httpx.Timeout(connect=2.0, read=8.0, write=5.0, pool=2.0)
MOTIONS = ("zoom_in", "punch_zoom", "pan_left", "zoom_out", "pan_right")
TRANSITIONS = ("cut", "fade", "wipeleft", "slideup")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")
_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)
_CLAUSE_PATTERNS = (
    re.compile(r",\s+and\s+", re.IGNORECASE),
    re.compile(r",\s+but\s+", re.IGNORECASE),
    re.compile(r";\s+"),
    re.compile(r"\s+[—–]\s+"),
    re.compile(r",\s+"),
)


def plan_reel(request: ReelRequest, settings: Settings | None = None) -> ReelPlan:
    """Build a timed plan, preferring a local LLM and falling back to heuristics."""
    if _llm_disabled(request):
        plan = plan_reel_heuristic(request)
    else:
        llm_plan = _plan_with_llm(request, settings) if settings is not None else None
        plan = llm_plan if llm_plan is not None else plan_reel_heuristic(request)
    return apply_frame_descriptions(plan, request.frame_descriptions)


def apply_frame_descriptions(plan: ReelPlan, descriptions: list[str] | None) -> ReelPlan:
    """Override each beat's visual prompt with the user's photo-frame description."""
    cleaned = [(item or "").strip() for item in (descriptions or [])]
    if not any(cleaned):
        return plan
    segments: list[ReelSegment] = []
    for segment in plan.segments:
        description = cleaned[segment.index] if segment.index < len(cleaned) else ""
        if description:
            segments.append(segment.model_copy(update={"visual_prompt": description}))
        else:
            segments.append(segment)
    return plan.model_copy(update={"segments": segments})


def plan_reel_heuristic(request: ReelRequest) -> ReelPlan:
    """Deterministic sentence-preserving planner used when no local LLM is reachable."""
    sentences = split_script_sentences(request.script)
    hook = _hook_text(request, sentences)
    body_units = _body_units(request, sentences, hook)
    units = _expand_long_sentences(body_units)
    texts = [hook, *units] if units else [hook]
    durations = allocate_durations(texts, float(request.duration_seconds))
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


def split_script_sentences(script: str) -> list[str]:
    """Split a script into complete sentences and non-empty lines, keeping punctuation."""
    units: list[str] = []
    raw = (script or "").strip()
    if not raw:
        return []
    lines = [line.strip() for line in raw.splitlines()]
    if not any(lines):
        lines = [raw]
    for line in lines:
        if not line:
            continue
        pieces = [part.strip() for part in _SENTENCE_SPLIT.split(line) if part.strip()]
        units.extend(pieces or [line])
    return units


def spoken_words(text: str) -> list[str]:
    """Return spoken word tokens while keeping hyphenated compounds intact."""
    return _WORD.findall(text or "")


def allocate_durations(texts: list[str], target_duration: float) -> list[float]:
    """Share the exact target duration across beats in proportion to spoken length."""
    if not texts:
        return []
    target = float(target_duration)
    weights = [max(1, len(spoken_words(text) or text.split())) for text in texts]
    if len(texts) == 1:
        return [round(target, 3)]
    total_weight = sum(weights) or 1
    hook = target * (weights[0] / total_weight)
    hook = min(HOOK_MAX, max(HOOK_MIN, hook))
    hook = min(hook, max(HOOK_MIN, target - 0.8 * (len(texts) - 1)))
    remaining = max(0.05 * (len(texts) - 1), target - hook)
    body_weights = weights[1:]
    body_total = sum(body_weights) or 1
    body = [remaining * (weight / body_total) for weight in body_weights]
    return _normalize_durations([hook, *body], target)


def build_caption_chunks(text: str, start_sec: float, end_sec: float) -> list[CaptionChunk]:
    """Group 2–4 natural words per chunk and keep original punctuation attached."""
    words = [part for part in re.split(r"\s+", (text or "").strip()) if part]
    if not words:
        return []
    groups: list[list[str]] = []
    index = 0
    while index < len(words):
        remaining = len(words) - index
        if remaining <= 4:
            if remaining == 1 and groups and len(groups[-1]) < 4:
                groups[-1].append(words[index])
                break
            groups.append(words[index:])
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
        highlight = max(group, key=lambda item: len(item.strip(".,!?;:—–")))
        chunks.append(
            CaptionChunk(
                text=" ".join(group),
                start_sec=round(cursor, 3),
                end_sec=round(chunk_end, 3),
                highlight_word=highlight.strip(".,!?;:—–"),
            )
        )
        cursor = chunk_end
    return chunks


def plan_matches_script(plan: ReelPlan, script: str, *, hook_override: str | None = None) -> bool:
    """Return True when planned beats keep the user's wording, punctuation, and sentence breaks."""
    sentences = split_script_sentences(script)
    if not sentences or not plan.segments:
        return False
    planned_texts = [segment.text.strip() for segment in plan.segments if segment.text.strip()]
    if not planned_texts:
        return False
    hook_already_in_script = bool(
        hook_override and sentences and sentences[0].strip().lower() == hook_override.strip().lower()
    )
    original_words = spoken_words(
        " ".join(sentences if not hook_override or hook_already_in_script else [hook_override, *sentences])
    )
    planned_words = spoken_words(" ".join(planned_texts))
    if hook_override and not hook_already_in_script:
        override_words = spoken_words(hook_override)
        script_words = spoken_words(script)
        if planned_words[: len(override_words)] != override_words:
            return False
        planned_words = planned_words[len(override_words) :]
        original_words = script_words
    if planned_words != original_words:
        return False
    joined_plan = " ".join(planned_texts)
    for sentence in sentences:
        if sentence not in joined_plan and not _sentence_covered(sentence, planned_texts):
            return False
        for mark in (".", ",", "!", "?", "—", "–", "-", ";"):
            if mark in sentence and mark not in joined_plan:
                return False
    return not _fuses_sentences(planned_texts, sentences)


def _plan_with_llm(request: ReelRequest, settings: Settings) -> ReelPlan | None:
    payload = _llm_complete(settings, request)
    if not payload:
        return None
    try:
        parsed = _extract_json(payload)
        hook = str(parsed.get("hook_text") or "").strip() or _hook_text(request, split_script_sentences(request.script))
        raw_segments = parsed.get("segments")
        if not isinstance(raw_segments, list) or not raw_segments:
            return None
        texts: list[str] = [hook]
        prompts: list[str] = [_visual_prompt(hook, request.tone, True)]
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
        if len(texts) < 1:
            return None
        durations = allocate_durations(texts, float(request.duration_seconds))
        plan = _assemble_plan(
            request,
            hook_text=hook,
            texts=texts,
            durations=durations,
            visual_prompts=prompts,
            planner_source="local_llm",
        )
        if not plan_matches_script(plan, request.script, hook_override=request.hook_override):
            return None
        return plan
    except (TypeError, ValueError, KeyError, json.JSONDecodeError):
        return None


def _llm_complete(settings: Settings, request: ReelRequest) -> str | None:
    instruction = (
        "You plan short vertical TikTok/Reels videos. Return ONLY JSON with keys "
        "hook_text (string) and segments (array). Each segment has text, visual_prompt, "
        "and duration_sec. Copy the user's script wording exactly, including hyphens and "
        "punctuation. Use the Hook field as the opening beat when it is provided. "
        "Keep Body sentences as their own beats and keep the CTA as the closing beat. "
        "Each remaining sentence must stay its own complete beat. Never drop words, never "
        "rewrite the script, and never glue the end of one sentence onto the next. "
        "Keep every spoken sentence 100% intact. Expand only the visual_prompt fields into rich "
        "ComfyUI scene descriptions with subject, setting, lighting, camera, and 9:16 composition. "
        f"Segment durations must fill exactly {request.duration_seconds} seconds in proportion "
        f"to spoken word count. Tone: {request.tone}. Visual prompts should describe a 9:16 cinematic shot."
    )
    body = {
        "model": _selected_llm_model(request, settings),
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": instruction},
            {
                "role": "user",
                "content": (
                    f"Duration: {request.duration_seconds}s\n"
                    f"Hook: {request.hook or request.hook_override or ''}\n"
                    f"Body: {request.body or ''}\n"
                    f"CTA: {request.cta or ''}\n"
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


def _hook_text(request: ReelRequest, sentences: list[str]) -> str:
    if request.hook_override:
        return request.hook_override.strip()
    if sentences:
        return sentences[0]
    return (request.script or "").strip() or "Wait — watch this."


def _body_units(request: ReelRequest, sentences: list[str], hook: str) -> list[str]:
    if request.body or request.cta:
        units: list[str] = []
        if request.body:
            units.extend(split_script_sentences(request.body))
        if request.cta:
            units.extend(split_script_sentences(request.cta))
        return units
    if request.hook_override:
        remaining = list(sentences)
        if remaining and remaining[0].strip().lower() == hook.strip().lower():
            remaining = remaining[1:]
        return remaining
    if sentences and sentences[0] == hook:
        return sentences[1:]
    if sentences:
        return sentences[1:] if len(sentences) > 1 else []
    leftover = (request.script or "").strip()
    if leftover.lower().startswith(hook.lower()):
        leftover = leftover[len(hook) :].strip()
    return split_script_sentences(leftover)


def _expand_long_sentences(sentences: list[str]) -> list[str]:
    expanded: list[str] = []
    for sentence in sentences:
        expanded.extend(_split_long_sentence(sentence))
    return expanded


def _split_long_sentence(sentence: str) -> list[str]:
    text = (sentence or "").strip()
    if len(spoken_words(text)) <= LONG_SENTENCE_WORDS:
        return [text] if text else []
    split_at = _best_clause_split(text)
    if split_at is None:
        return [text]
    left, right = split_at
    return [*_split_long_sentence(left), *_split_long_sentence(right)]


def _best_clause_split(sentence: str) -> tuple[str, str] | None:
    midpoint = max(1, len(sentence) // 2)
    best: tuple[int, str, str] | None = None
    for pattern in _CLAUSE_PATTERNS:
        for match in pattern.finditer(sentence):
            left = sentence[: match.end()].strip()
            right = sentence[match.end() :].strip()
            if len(spoken_words(left)) < MIN_CLAUSE_WORDS or len(spoken_words(right)) < MIN_CLAUSE_WORDS:
                continue
            distance = abs(match.start() - midpoint)
            if best is None or distance < best[0]:
                best = (distance, left, right)
        if best is not None:
            return best[1], best[2]
    return None


def _sentence_covered(sentence: str, planned_texts: list[str]) -> bool:
    target = spoken_words(sentence)
    if not target:
        return True
    planned = spoken_words(" ".join(planned_texts))
    return _contains_sequence(planned, target)


def _contains_sequence(haystack: list[str], needle: list[str]) -> bool:
    if not needle:
        return True
    limit = len(haystack) - len(needle) + 1
    return any(haystack[index : index + len(needle)] == needle for index in range(max(0, limit)))


def _fuses_sentences(planned_texts: list[str], sentences: list[str]) -> bool:
    if len(sentences) < 2:
        return False
    for text in planned_texts:
        hits = [index for index, sentence in enumerate(sentences) if _overlap_words(text, sentence)]
        if len(hits) < 2:
            continue
        for left, right in zip(hits, hits[1:], strict=False):
            if right != left + 1:
                return True
            first = sentences[left]
            second = sentences[right]
            if first[-1:] not in {".", "!", "?"} and first not in text:
                return True
            marker = first[-1] if first[-1:] in {".", "!", "?"} else ""
            if marker and marker not in text:
                return True
            first_tail = spoken_words(first)[-1:]
            second_head = spoken_words(second)[:1]
            if first_tail and second_head:
                fused = f"{first_tail[0]} {second_head[0]}"
                compact = " ".join(spoken_words(text))
                if fused.lower() in compact.lower() and (not marker or marker not in text):
                    return True
    return False


def _overlap_words(text: str, sentence: str) -> bool:
    planned = {word.lower() for word in spoken_words(text)}
    original = [word.lower() for word in spoken_words(sentence)]
    if not original:
        return False
    matched = sum(1 for word in original if word in planned)
    return matched >= max(1, min(3, len(original)))


def _normalize_durations(values: list[float], total: float) -> list[float]:
    if not values:
        return []
    cleaned = [max(0.05, float(value)) for value in values]
    scale = total / sum(cleaned)
    scaled = [round(value * scale, 3) for value in cleaned]
    drift = round(total - sum(scaled), 3)
    scaled[-1] = round(scaled[-1] + drift, 3)
    return scaled


def _llm_disabled(request: ReelRequest) -> bool:
    return (request.llm_model or "auto").strip().lower() in {"off", "none", "disabled"}


def _selected_llm_model(request: ReelRequest, settings: Settings) -> str:
    chosen = (request.llm_model or "auto").strip()
    if chosen and chosen.lower() not in {"auto", "off", "none", "disabled"}:
        return chosen
    return request.model or settings.model


def _visual_prompt(text: str, tone: str, is_hook: bool) -> str:
    framing = "extreme close-up hook shot" if is_hook else "dynamic vertical b-roll"
    return f"{tone} {framing}, cinematic lighting, 9:16, illustrating: {text[:180]}"
