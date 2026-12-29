"""Reels planner, engines, renderer helpers, and API tests."""

from __future__ import annotations

import base64
import json
import subprocess
import time
import wave
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from local_agent.config import load_settings
from local_agent.reels.detection import detect_reel_models
from local_agent.reels.frame_text import (
    format_photo_frames,
    generate_photo_frame_texts,
    parse_photo_frame_descriptions,
)
from local_agent.reels.models import (
    ReelFrameTextRequest,
    ReelPhotoFrame,
    ReelPlan,
    ReelRequest,
    ReelSegment,
)
from local_agent.reels.music import write_procedural_track
from local_agent.reels.pipeline import (
    materialize_reel_references,
    render_plan_frames,
    save_reel_reference,
)
from local_agent.reels.planner import (
    build_caption_chunks,
    plan_matches_script,
    plan_reel,
    plan_reel_heuristic,
    realign_plan_to_audio,
    split_script_sentences,
)
from local_agent.reels.recommendations import PIPER_VOICES, recommend_reels_setup
from local_agent.reels.renderer import (
    build_final_command,
    build_segment_command,
    ffmpeg_available,
    find_ffmpeg,
    render_reel,
    write_ass_subtitles,
)
from local_agent.reels.tts import (
    SilentTTSEngine,
    _sapi_speak,
    synthesize_plan,
    wav_duration,
    write_silent_wav,
)
from local_agent.reels.visuals import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    ComfyUIVisualEngine,
    KineticVisualEngine,
    fit_cover,
    render_kinetic_frame,
    screenshot_for_segment,
    select_visual_engine,
)
from local_agent.web.app import create_app

SCRIPT = (
    "Stop scrolling because this planning trick works. "
    "Most people write a huge list and freeze. "
    "Pick one outcome and take the first tiny step. "
    "Start a ten minute timer and keep moving. "
    "Save this and try it before lunch today."
)

AUSTIN_SCRIPT = "\n".join(
    [
        "Stop scrolling — this 30-second trick changes how you plan your day.",
        "Most people start with a huge to-do list and freeze.",
        "Pick one outcome, write the first tiny step, and start a 10-minute timer.",
        "When the timer ends, you already have momentum.",
        "Save this and try it before lunch.",
    ]
)


@pytest.fixture
def client(sample_workspace: Path, tmp_path: Path) -> TestClient:
    settings = load_settings(workspace=sample_workspace, runs_dir=tmp_path / "runs")
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.mark.parametrize("duration", [15, 30, 45])
def test_planner_hits_exact_duration_and_hook(duration: int) -> None:
    plan = plan_reel_heuristic(ReelRequest(script=SCRIPT, duration_seconds=duration, tone="energetic"))
    assert plan.target_duration == duration
    assert plan.segments
    assert plan.segments[0].is_hook is True
    hook_len = plan.segments[0].end_sec - plan.segments[0].start_sec
    assert 2.5 <= hook_len <= 4.5
    assert plan.segments[0].start_sec == 0
    assert plan.segments[-1].end_sec == duration
    total = sum(segment.end_sec - segment.start_sec for segment in plan.segments)
    assert abs(total - duration) < 0.02
    for segment in plan.segments:
        assert segment.caption_chunks
        for chunk in segment.caption_chunks:
            words = chunk.text.split()
            assert 1 <= len(words) <= 4
            assert chunk.start_sec >= segment.start_sec - 0.001
            assert chunk.end_sec <= segment.end_sec + 0.001


def test_caption_chunks_group_two_to_four_words() -> None:
    chunks = build_caption_chunks("one two three four five six seven", 0.0, 3.5)
    assert chunks
    assert chunks[0].start_sec == 0.0
    assert chunks[-1].end_sec == 3.5
    assert all(1 <= len(chunk.text.split()) <= 4 for chunk in chunks)


def test_hook_override_is_used() -> None:
    plan = plan_reel_heuristic(
        ReelRequest(script=SCRIPT, duration_seconds=30, hook_override="Watch this first")
    )
    assert "Watch this first" in plan.hook_text


def test_procedural_music_writes_valid_wav(tmp_path: Path) -> None:
    path = tmp_path / "bed.wav"
    write_procedural_track("lofi", 2.0, path)
    with wave.open(str(path), "rb") as handle:
        assert handle.getnchannels() == 2
        assert handle.getsampwidth() == 2
        assert handle.getnframes() > 1000
        duration = handle.getnframes() / handle.getframerate()
    assert abs(duration - 2.0) < 0.05


def test_kinetic_engine_writes_vertical_png(tmp_path: Path) -> None:
    plan = plan_reel_heuristic(ReelRequest(script=SCRIPT, duration_seconds=15))
    engine = KineticVisualEngine()
    output = tmp_path / "frame.png"
    engine.render_segment(plan.segments[0], output, tone="bold")
    with Image.open(output) as image:
        assert image.size == (FRAME_WIDTH, FRAME_HEIGHT)
        assert image.mode == "RGB"
    frame = render_kinetic_frame(plan.segments[1], tone="calm")
    assert frame.size == (1080, 1920)


def test_kinetic_frames_omit_beat_numbers_and_debug_badges(monkeypatch: pytest.MonkeyPatch) -> None:
    drawn: list[str] = []
    original = ImageDraw.ImageDraw.text

    def capture(self, xy, text, *args, **kwargs):  # noqa: ANN001
        drawn.append(str(text))
        return original(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture)
    plan = plan_reel_heuristic(ReelRequest(script=SCRIPT, duration_seconds=15))
    for segment in plan.segments:
        frame = render_kinetic_frame(segment, tone=plan.tone)
        assert frame.size == (FRAME_WIDTH, FRAME_HEIGHT)
        assert frame.mode == "RGB"
    blob = " ".join(drawn).upper()
    assert "BEAT 1" not in blob
    assert "BEAT 2" not in blob
    assert "BEAT 01" not in blob
    assert "HOOK" not in blob
    assert "STEP" not in blob
    assert "LOCAL REEL" not in blob
    assert drawn == []


def test_silent_tts_realigns_caption_timestamps(tmp_path: Path) -> None:
    plan = plan_reel_heuristic(ReelRequest(script=SCRIPT, duration_seconds=15))
    aligned, voice, engine_id, note = synthesize_plan(
        plan,
        tmp_path / "audio",
        engine=SilentTTSEngine(),
    )
    assert engine_id == "silent_fallback"
    assert note
    assert voice.is_file()
    assert abs(wav_duration(voice) - 15) < 0.05
    assert aligned.segments[-1].end_sec == 15
    assert aligned.segments[0].caption_chunks
    rebuilt = realign_plan_to_audio(plan, [2.4] + [3.15] * (len(plan.segments) - 1), 15)
    assert rebuilt.segments[-1].end_sec == 15


def test_ass_and_ffmpeg_command_construction(tmp_path: Path) -> None:
    plan = plan_reel_heuristic(ReelRequest(script=SCRIPT, duration_seconds=15))
    ass_path = write_ass_subtitles(plan, tmp_path / "captions.ass")
    text = ass_path.read_text(encoding="utf-8")
    assert "PlayResX: 1080" in text
    assert "PlayResY: 1920" in text
    assert "Dialogue:" in text
    command = build_segment_command(
        "ffmpeg",
        tmp_path / "frame.png",
        tmp_path / "clip.mp4",
        duration=2.5,
        motion="punch_zoom",
    )
    joined = " ".join(command)
    assert "zoompan=" in joined
    assert "1080x1920" in joined
    final = build_final_command(
        "ffmpeg",
        video_path=tmp_path / "video.mp4",
        voice_path=tmp_path / "voice.wav",
        music_path=tmp_path / "music.wav",
        ass_path=ass_path,
        output_path=tmp_path / "reel.mp4",
        duration=15,
        burn_ass=True,
        hook_text=plan.hook_text,
    )
    final_joined = " ".join(final)
    assert "1080" not in final_joined or "libx264" in final_joined
    assert "yuv420p" in final_joined
    assert "+faststart" in final_joined
    assert "amix=" in final_joined
    assert "aac" in final_joined


@pytest.mark.skipif(not ffmpeg_available(), reason="FFmpeg is required for a real reel render")
def test_end_to_end_ffmpeg_render(tmp_path: Path) -> None:
    plan = plan_reel_heuristic(ReelRequest(script=SCRIPT, duration_seconds=15, music_mood="upbeat"))
    frames = []
    engine = KineticVisualEngine()
    for segment in plan.segments:
        path = tmp_path / f"frame_{segment.index:02d}.png"
        engine.render_segment(segment, path, tone=plan.tone)
        frames.append(path)
    aligned, voice, _engine, _note = synthesize_plan(plan, tmp_path / "audio", engine=SilentTTSEngine())
    music = tmp_path / "music.wav"
    write_procedural_track("upbeat", 15, music)
    output = tmp_path / "reel.mp4"
    render_reel(
        aligned,
        frame_paths=frames,
        voice_path=voice,
        music_path=music,
        work_dir=tmp_path / "render",
        output_path=output,
    )
    assert output.is_file()
    assert output.stat().st_size > 5000
    probe = find_ffmpeg()
    assert probe
    probed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
            str(output),
        ],
        capture_output=True,
        check=True,
        text=True,
    )
    info = json.loads(probed.stdout)
    duration = float(info["format"]["duration"])
    video_stream = next(stream for stream in info["streams"] if stream.get("width"))
    assert abs(duration - 15) < 0.2
    assert video_stream["width"] == 1080
    assert video_stream["height"] == 1920


def test_frame_descriptions_override_visual_prompts() -> None:
    request = ReelRequest(
        script=SCRIPT,
        duration_seconds=15,
        llm_model="off",
        frame_descriptions=["neon alley close-up", "", "sunlit desk with a saved note"],
    )
    plan = plan_reel(request)
    assert plan.segments[0].visual_prompt == "neon alley close-up"
    assert plan.segments[2].visual_prompt == "sunlit desk with a saved note"
    assert plan.segments[1].visual_prompt != ""


def test_reels_capabilities_and_plan_endpoints(client: TestClient) -> None:
    caps = client.get("/api/reels/capabilities")
    assert caps.status_code == 200
    payload = caps.json()
    assert payload["ok"] is True
    assert "ffmpeg_available" in payload
    assert any(engine["id"] == "kinetic" and engine["available"] for engine in payload["visual_engines"])
    assert any(engine["id"] == "silent_fallback" for engine in payload["tts_engines"])
    plan = client.post("/api/reels/plan", json={"script": SCRIPT, "duration_seconds": 30})
    assert plan.status_code == 200
    body = plan.json()["plan"]
    assert body["target_duration"] == 30
    assert body["segments"][0]["is_hook"] is True
    sectioned = client.post(
        "/api/reels/plan",
        json={
            "hook": "Stop scrolling — this 30-second trick changes how you plan your day.",
            "body": "Most people start with a huge to-do list and freeze.",
            "cta": "Save this and try it before lunch.",
            "duration_seconds": 30,
        },
    )
    assert sectioned.status_code == 200
    section_plan = sectioned.json()["plan"]
    assert section_plan["segments"][0]["text"].startswith("Stop scrolling")
    assert section_plan["segments"][-1]["text"] == "Save this and try it before lunch."
    html = client.get("/").text
    assert "Reels Generator" in html
    assert 'id="reels-stepper"' in html
    assert "Generate Frames from Script" in html
    assert 'id="reels-edit-script"' in html
    assert 'id="reels-frame-overview"' in html
    assert 'id="reels-hook"' in html
    assert 'id="reels-llm-model"' in html
    assert "Local LLM (Prompt Enhancer)" in html
    assert "Auto (active local LLM)" in html
    assert "Off (use script as-is)" in html
    assert client.get("/static/reels.js").status_code == 200
    assert "llm_model" in client.get("/static/reels.js").text
    assert 'id="reels-frame-list"' in html
    assert "Photo frame description" in html
    assert "Photo frame description" in client.get("/static/reels.js").text
    described = client.post(
        "/api/reels/plan",
        json={
            "hook": "Stop scrolling — this 30-second trick changes how you plan your day.",
            "body": "Most people start with a huge to-do list and freeze.",
            "cta": "Save this and try it before lunch.",
            "duration_seconds": 30,
            "llm_model": "off",
            "frame_descriptions": [
                "close-up of a phone lighting a dark desk, cyan rim light",
                "overhead shot of a tiny first step on a paper list",
                "wide 9:16 frame of a saved note on a sunlit table",
            ],
        },
    )
    assert described.status_code == 200
    described_plan = described.json()["plan"]
    assert described_plan["segments"][0]["visual_prompt"].startswith("close-up of a phone")


def test_reels_generate_history_and_job_poll(client: TestClient) -> None:
    if not ffmpeg_available():
        pytest.skip("FFmpeg is required for generate")
    response = client.post(
        "/api/reels/generate",
        json={
            "script": SCRIPT,
            "duration_seconds": 15,
            "tone": "educational",
            "music_mood": "cinematic",
            "visual_engine": "kinetic",
            "voice": "auto",
        },
    )
    assert response.status_code == 200
    job_id = response.json()["job_id"]
    deadline = time.time() + 180
    status = {}
    while time.time() < deadline:
        status = client.get(f"/api/reels/jobs/{job_id}").json()
        if status["status"] in {"done", "error"}:
            break
        time.sleep(0.4)
    assert status.get("status") == "done", status.get("error")
    video = client.get(f"/api/reels/video/{job_id}")
    assert video.status_code == 200
    assert video.headers["content-type"].startswith("video/mp4")
    poster = client.get(f"/api/reels/jobs/{job_id}/poster")
    assert poster.status_code == 200
    assert poster.headers["content-type"].startswith("image/png")
    frame = client.get(f"/api/reels/jobs/{job_id}/frames/0")
    assert frame.status_code == 200
    missing = client.get(f"/api/reels/jobs/{job_id}/frames/99")
    assert missing.status_code == 404
    download = client.get(f"/api/reels/download/{job_id}")
    assert download.status_code == 200
    history = client.get("/api/reels/history").json()
    assert any(item["job_id"] == job_id for item in history["jobs"])
    deleted = client.delete(f"/api/reels/jobs/{job_id}")
    assert deleted.status_code == 200
    history_after = client.get("/api/reels/history").json()
    assert all(item["job_id"] != job_id for item in history_after["jobs"])
    html = client.get("/").text
    js = client.get("/static/reels.js").text
    assert "reels-history-delete" in js
    assert 'id="reels-plan-details"' in html
    assert "<details id=\"reels-plan-details\"" in html


def test_llm_model_off_uses_heuristic_planner(monkeypatch: pytest.MonkeyPatch) -> None:
    called = {"count": 0}

    def boom(*_args, **_kwargs):
        called["count"] += 1
        raise AssertionError("LLM planner should stay off")

    monkeypatch.setattr("local_agent.reels.planner._plan_with_llm", boom)
    from local_agent.config import load_settings
    from local_agent.reels.planner import plan_reel

    settings = load_settings()
    plan = plan_reel(ReelRequest(script=SCRIPT, duration_seconds=15, llm_model="off"), settings)
    assert plan.planner_source == "heuristic"
    assert called["count"] == 0
    assert plan.segments[0].text.startswith("Stop scrolling")


def test_llm_model_selection_is_passed_to_planner(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, str] = {}

    def fake_complete(settings, request):
        captured["model"] = settings.model
        captured["llm_model"] = request.llm_model
        return None

    monkeypatch.setattr("local_agent.reels.planner._llm_complete", fake_complete)
    from local_agent.config import load_settings
    from local_agent.reels.pipeline import _settings_for_request
    from local_agent.reels.planner import _selected_llm_model, plan_reel

    settings = load_settings(model="qwen2.5:7b")
    request = ReelRequest(script=SCRIPT, duration_seconds=15, llm_model="mistral:latest")
    plan = plan_reel(request, settings)
    assert captured["llm_model"] == "mistral:latest"
    assert _selected_llm_model(request, settings) == "mistral:latest"
    assert plan.planner_source == "heuristic"
    overridden = _settings_for_request(settings, request)
    assert overridden.model == "mistral:latest"


def test_reels_plan_accepts_llm_model(client: TestClient) -> None:
    response = client.post(
        "/api/reels/plan",
        json={"script": SCRIPT, "duration_seconds": 15, "llm_model": "off"},
    )
    assert response.status_code == 200
    plan = response.json()["plan"]
    assert plan["planner_source"] == "heuristic"
    assert plan["segments"][0]["is_hook"] is True


def test_reels_rejects_empty_script(client: TestClient) -> None:
    response = client.post("/api/reels/plan", json={"script": "   ", "duration_seconds": 30})
    assert response.status_code == 422
    empty_sections = client.post(
        "/api/reels/plan",
        json={"hook": "  ", "body": "", "cta": None, "duration_seconds": 30},
    )
    assert empty_sections.status_code == 422


def test_hook_body_cta_sections_plan_as_separate_beats() -> None:
    request = ReelRequest(
        hook="Stop scrolling — this 30-second trick changes how you plan your day.",
        body=(
            "Most people start with a huge to-do list and freeze.\n"
            "Pick one outcome, write the first tiny step, and start a 10-minute timer.\n"
            "When the timer ends, you already have momentum."
        ),
        cta="Save this and try it before lunch.",
        duration_seconds=30,
    )
    plan = plan_reel_heuristic(request)
    texts = [segment.text for segment in plan.segments]
    assert plan.hook_text == "Stop scrolling — this 30-second trick changes how you plan your day."
    assert texts[0] == plan.hook_text
    assert texts[-1] == "Save this and try it before lunch."
    assert "Most people start with a huge to-do list and freeze." in texts
    assert "to-do" in " ".join(texts)
    assert "10-minute" in " ".join(texts)
    total = sum(segment.end_sec - segment.start_sec for segment in plan.segments)
    assert abs(total - 30) < 0.02


def test_write_silent_wav_duration(tmp_path: Path) -> None:
    path = tmp_path / "silent.wav"
    write_silent_wav(path, 1.25)
    assert abs(wav_duration(path) - 1.25) < 0.02


@pytest.mark.parametrize("duration", [15, 30, 45])
def test_austin_script_keeps_sentences_punctuation_and_duration(duration: int) -> None:
    plan = plan_reel_heuristic(ReelRequest(script=AUSTIN_SCRIPT, duration_seconds=duration))
    texts = [segment.text for segment in plan.segments]
    joined = " ".join(texts)
    assert plan.segments[0].text == "Stop scrolling — this 30-second trick changes how you plan your day."
    assert "Most people start with a huge to-do list and freeze." in texts
    assert "Pick one outcome, write the first tiny step, and start a 10-minute timer." in texts
    assert "When the timer ends, you already have momentum." in texts
    assert "Save this and try it before lunch." in texts
    assert "freeze Pick" not in joined
    assert "to do list" not in joined
    assert "10 minute" not in joined
    assert "to-do" in joined
    assert "10-minute" in joined
    assert "30-second" in joined
    assert "—" in joined
    sentences = split_script_sentences(AUSTIN_SCRIPT)
    assert sentences == [
        "Stop scrolling — this 30-second trick changes how you plan your day.",
        "Most people start with a huge to-do list and freeze.",
        "Pick one outcome, write the first tiny step, and start a 10-minute timer.",
        "When the timer ends, you already have momentum.",
        "Save this and try it before lunch.",
    ]
    for sentence in sentences:
        assert any(sentence == text or sentence in text for text in texts)
    total = sum(segment.end_sec - segment.start_sec for segment in plan.segments)
    assert abs(total - duration) < 0.02
    assert plan.segments[-1].end_sec == duration
    hook_len = plan.segments[0].end_sec - plan.segments[0].start_sec
    assert 2.5 <= hook_len <= 4.5
    for segment in plan.segments:
        for chunk in segment.caption_chunks:
            assert "to do" not in chunk.text
            assert 1 <= len(chunk.text.split()) <= 4


def test_caption_chunks_keep_punctuation_and_hyphens() -> None:
    chunks = build_caption_chunks("Pick one outcome, write the first tiny step, and start a 10-minute timer.", 0.0, 4.0)
    joined = " ".join(chunk.text for chunk in chunks)
    assert "10-minute" in joined
    assert "outcome," in joined
    assert all(1 <= len(chunk.text.split()) <= 4 for chunk in chunks)


def test_mangled_llm_plan_is_rejected() -> None:
    broken = ReelPlan(
        hook_text="Stop scrolling — this 30-second trick changes how you plan your day.",
        target_duration=30,
        tone="energetic",
        planner_source="local_llm",
        segments=[
            ReelSegment(
                index=0,
                text="Stop scrolling — this 30-second trick changes how you plan your day.",
                start_sec=0,
                end_sec=3,
                is_hook=True,
                visual_prompt="hook",
                motion="zoom_in",
                transition="cut",
            ),
            ReelSegment(
                index=1,
                text="Most people start with a huge",
                start_sec=3,
                end_sec=6,
                is_hook=False,
                visual_prompt="beat",
                motion="punch_zoom",
                transition="fade",
            ),
            ReelSegment(
                index=2,
                text="to do list and freeze Pick",
                start_sec=6,
                end_sec=9,
                is_hook=False,
                visual_prompt="beat",
                motion="pan_left",
                transition="wipeleft",
            ),
        ],
    )
    assert plan_matches_script(broken, AUSTIN_SCRIPT) is False
    clean = plan_reel_heuristic(ReelRequest(script=AUSTIN_SCRIPT, duration_seconds=30))
    assert plan_matches_script(clean, AUSTIN_SCRIPT) is True


def test_reels_save_copies_mp4_without_clobbering(
    client: TestClient, sample_workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    downloads = tmp_path / "Downloads"
    monkeypatch.setenv("LOCAL_AGENT_DOWNLOADS_DIR", str(downloads))
    job_id = "savejob01"
    job_dir = sample_workspace / "reels" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    payload = b"fake-mp4-bytes"
    (job_dir / "reel.mp4").write_bytes(payload)
    first = client.post(f"/api/reels/save/{job_id}")
    assert first.status_code == 200
    body = first.json()
    saved = Path(body["saved_path"])
    assert saved.is_file()
    assert saved.read_bytes() == payload
    assert saved.parent == downloads
    assert body["filename"].startswith("reel-")
    assert body["filename"].endswith(".mp4")
    assert body["size_bytes"] == len(payload)
    saved.write_bytes(b"already-there")
    second = client.post(f"/api/reels/save/{job_id}")
    assert second.status_code == 200
    second_path = Path(second.json()["saved_path"])
    assert second_path != saved
    assert second_path.is_file()
    assert saved.read_bytes() == b"already-there"
    download = client.get(f"/api/reels/download/{job_id}")
    assert download.status_code == 200
    assert download.headers["content-type"].startswith("video/mp4")
    assert "attachment" in download.headers.get("content-disposition", "")
    assert download.headers.get("cache-control") == "no-store"


def test_reels_recommendations_and_voice_catalog(client: TestClient) -> None:
    response = client.get("/api/reels/recommendations")
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["voices"]
    ids = {item["id"] for item in payload["voices"]}
    assert {spec.id for spec in PIPER_VOICES} <= ids
    assert any(item["id"] == "kinetic" for item in payload["visual_models"])
    assert "hardware_summary" in payload
    caps = client.get("/api/reels/capabilities").json()
    assert "recommendations" in caps
    html = client.get("/").text
    js = client.get("/static/reels.js").text
    assert "Copy Segments &amp; Captions" in html
    assert 'id="reels-hook"' in html
    assert 'id="reels-body"' in html
    assert 'id="reels-cta"' in html
    assert "Voices &amp; Visual Models (Fitted to Your Hardware)" in html
    assert html.index("Generate Reel") < html.index("Voices &amp; Visual Models (Fitted to Your Hardware)")
    assert html.index("Preview Segments") < html.index("Voices &amp; Visual Models (Fitted to Your Hardware)")
    assert "reels-download" in html
    assert "reels-open-folder" in html
    assert "/api/reels/save/" in js
    assert "execCommand" in js
    recs = recommend_reels_setup()
    assert recs["voices"][0]["hardware_fit"]


def test_piper_voice_install_downloads_onnx_pair(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices_dir = tmp_path / "piper-voices"
    monkeypatch.setenv("LOCAL_AGENT_PIPER_VOICES", str(voices_dir))
    downloaded: list[str] = []

    class FakeResponse:
        def __init__(self, url: str) -> None:
            self.url = url

        def raise_for_status(self) -> None:
            return None

        def iter_bytes(self):
            yield b"onnx-bytes" if self.url.endswith(".onnx") else b'{"audio":{}}'

        def __enter__(self):
            return self

        def __exit__(self, *args: object) -> None:
            return None

    class FakeClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def stream(self, method: str, url: str) -> FakeResponse:
            downloaded.append(url)
            return FakeResponse(url)

        def close(self) -> None:
            return None

        def __enter__(self):
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr("local_agent.reels.recommendations.httpx.Client", FakeClient)
    monkeypatch.setattr("local_agent.reels.recommendations.find_piper_binary", lambda: "/usr/bin/piper")
    response = client.post("/api/reels/voices/install", json={"voice_id": "en_US-ryan-medium"})
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert (voices_dir / "en_US-ryan-medium.onnx").is_file()
    assert (voices_dir / "en_US-ryan-medium.onnx.json").is_file()
    assert any(url.endswith("en_US-ryan-medium.onnx") for url in downloaded)
    unknown = client.post("/api/reels/voices/install", json={"voice_id": "not-a-voice"})
    assert unknown.status_code == 400


def test_sapi_speak_keeps_apostrophes_off_the_powershell_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    def fake_run(command, capture_output=False, check=False, **kwargs):
        captured["command"] = command
        captured["env"] = kwargs.get("env") or {}
        wav = Path(str(captured["env"]["LOCAL_AGENT_SAPI_WAV"]))
        write_silent_wav(wav, 0.2)

        class Result:
            returncode = 0
            stdout = b""
            stderr = b""

        return Result()

    monkeypatch.setattr("local_agent.reels.tts.subprocess.run", fake_run)
    output = tmp_path / "voice_05.wav"
    spoken = "That's why you somehow get almost nothing important done."
    _sapi_speak(spoken, output, "Microsoft David Desktop")
    command = captured["command"]
    assert isinstance(command, list)
    joined = " ".join(str(part) for part in command)
    assert "That's" not in joined
    assert "Speak('" not in joined
    env = captured["env"]
    assert isinstance(env, dict)
    assert env["LOCAL_AGENT_SAPI_TEXT"] == spoken
    assert env["LOCAL_AGENT_SAPI_VOICE"] == "Microsoft David Desktop"
    assert env["LOCAL_AGENT_SAPI_WAV"] == str(output)
    assert output.is_file()


def _solid_png(path: Path, size: tuple[int, int], color: tuple[int, int, int]) -> Path:
    Image.new("RGB", size, color).save(path, format="PNG")
    return path


def test_screenshot_distribution_cycles_across_segments(tmp_path: Path) -> None:
    shots = [_solid_png(tmp_path / f"shot_{index}.png", (80, 40), (index * 40, 20, 80)) for index in range(2)]
    assert screenshot_for_segment(shots, 0) == shots[0]
    assert screenshot_for_segment(shots, 1) == shots[1]
    assert screenshot_for_segment(shots, 2) == shots[0]
    assert screenshot_for_segment([], 0) is None
    one = [shots[0]]
    assert screenshot_for_segment(one, 4) == shots[0]


def test_fit_cover_crops_without_stretching() -> None:
    wide = Image.new("RGB", (400, 100), (255, 0, 0))
    framed = fit_cover(wide, FRAME_WIDTH, FRAME_HEIGHT)
    assert framed.size == (FRAME_WIDTH, FRAME_HEIGHT)
    # A 4:1 source cover-cropped to 9:16 must keep red pixels rather than letterbox.
    assert framed.getpixel((FRAME_WIDTH // 2, FRAME_HEIGHT // 2))[0] > 200


def test_kinetic_engine_uses_screenshot_background(tmp_path: Path) -> None:
    shot = _solid_png(tmp_path / "ui.png", (300, 200), (12, 200, 90))
    plan = plan_reel_heuristic(ReelRequest(script=SCRIPT, duration_seconds=15))
    engine = KineticVisualEngine(references=[shot])
    output = tmp_path / "frame.png"
    engine.render_segment(plan.segments[0], output, tone="calm")
    with Image.open(output) as image:
        assert image.size == (FRAME_WIDTH, FRAME_HEIGHT)


def test_select_comfyui_engine_does_not_silently_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "local_agent.reels.visuals.probe_comfyui",
        lambda _url=None: {"connected": False, "hint": "ComfyUI is offline."},
    )
    monkeypatch.setattr(
        "local_agent.reels.visuals.scan_comfy_assets",
        lambda _url=None: {"connected": False, "vaes": [], "clips": [], "checkpoints": [], "diffusion_models": []},
    )
    engine = select_visual_engine("comfyui")
    assert engine.id == "comfyui"
    assert engine.strict is True


def test_comfy_visual_engine_txt2img_and_img2img(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = plan_reel_heuristic(ReelRequest(script=SCRIPT, duration_seconds=15))
    shot = _solid_png(tmp_path / "shot.png", (320, 180), (30, 40, 200))
    captured: list[dict] = []

    def fake_probe(_url=None):
        return {
            "connected": True,
            "base_url": "http://127.0.0.1:8188",
            "checkpoints": [],
            "diffusion_models": [{"name": "z_image_turbo_bf16.safetensors", "family": "Z-Image"}],
            "loras": ["film_grain.safetensors"],
            "vaes": ["ae.safetensors"],
            "clips": ["t5xxl_fp16.safetensors", "qwen_3_4b.safetensors"],
        }

    def fake_scan(_url=None):
        return fake_probe()

    def fake_upload(base_url, filename, image_bytes, content_type="image/png"):
        captured.append({"upload": filename, "bytes": len(image_bytes)})
        return {"name": filename, "subfolder": "", "type": "input", "filename": filename}

    def fake_run(base_url, workflow, output_dir, metadata=None, **_kwargs):
        captured.append({"workflow": workflow, "metadata": metadata or {}})
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = "scene.png"
        Image.new("RGB", (768, 1344), (90, 20, 20)).save(output_dir / filename)
        return {"prompt_id": "p1", "images": [{"filename": filename}], "workflow": workflow}

    monkeypatch.setattr("local_agent.reels.visuals.probe_comfyui", fake_probe)
    monkeypatch.setattr("local_agent.reels.visuals.scan_comfy_assets", fake_scan)
    monkeypatch.setattr("local_agent.reels.visuals.upload_image", fake_upload)
    monkeypatch.setattr("local_agent.reels.visuals.run_workflow", fake_run)
    monkeypatch.setattr("local_agent.reels.visuals.resolve_comfyui_url", lambda url=None: "http://127.0.0.1:8188")

    txt_engine = ComfyUIVisualEngine(
        model="z_image_turbo_bf16.safetensors",
        loras=[{"name": "film_grain.safetensors", "strength_model": 0.7, "strength_clip": 0.6}],
        style="cinematic neon cyberpunk UI showcase",
        strict=True,
    )
    txt_out = tmp_path / "txt.png"
    txt_engine.render_segment(plan.segments[0], txt_out, tone="bold")
    txt_workflow = next(item["workflow"] for item in captured if "workflow" in item)
    assert txt_workflow["10"]["inputs"]["clip_name"] == "qwen_3_4b.safetensors"
    assert txt_workflow["10"]["inputs"]["type"] == "lumina2"
    assert txt_workflow["5"]["class_type"] == "EmptySD3LatentImage"
    assert txt_workflow["100"]["inputs"]["lora_name"] == "film_grain.safetensors"
    assert "cinematic neon cyberpunk UI showcase" in txt_workflow["2"]["inputs"]["text"]
    with Image.open(txt_out) as image:
        assert image.size == (FRAME_WIDTH, FRAME_HEIGHT)

    captured.clear()
    edit_engine = ComfyUIVisualEngine(
        model="z_image_turbo_bf16.safetensors",
        denoise=0.58,
        style="clean studio lighting",
        references=[shot],
        strict=True,
    )
    edit_out = tmp_path / "edit.png"
    edit_engine.render_segment(plan.segments[1], edit_out, tone="educational")
    assert any("upload" in item for item in captured)
    edit_workflow = next(item["workflow"] for item in captured if "workflow" in item)
    assert edit_workflow["4"]["class_type"] == "LoadImage"
    assert edit_workflow["12"]["class_type"] == "ImageScale"
    assert edit_workflow["6"]["inputs"]["denoise"] == 0.58
    assert "clean studio lighting" in edit_workflow["2"]["inputs"]["text"]


def test_reels_reference_upload_and_generate_payload(
    client: TestClient, sample_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    buffer = BytesIO()
    Image.new("RGB", (64, 36), (10, 20, 30)).save(buffer, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    uploaded = client.post("/api/reels/references", json={"filename": "ui.png", "data_url": data_url})
    assert uploaded.status_code == 200
    ref = uploaded.json()
    assert ref["ok"] is True
    preview = client.get(ref["url"])
    assert preview.status_code == 200

    saved = save_reel_reference(sample_workspace, "ui.png", buffer.getvalue())
    paths = materialize_reel_references(
        ReelRequest(script=SCRIPT, duration_seconds=15, reference_ids=[saved["id"]]),
        sample_workspace / "reels" / "jobrefs",
        sample_workspace,
    )
    assert paths and paths[0].is_file()

    html = client.get("/").text
    js = client.get("/static/reels.js").text
    assert 'id="reels-comfy-panel"' in html
    assert 'id="reels-ref-dropzone"' in html
    assert 'id="reels-denoise"' in html
    assert 'id="reels-visual-style"' in html
    assert "reference_ids" in js
    assert "/api/reels/references" in js
    assert "/api/comfyui/pairing" in js

    missing = client.post(
        "/api/reels/generate",
        json={"script": SCRIPT, "duration_seconds": 15, "reference_ids": ["missing.png"]},
    )
    assert missing.status_code == 404


def test_reels_generate_comfyui_screenshots_reports_progress(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    buffer = BytesIO()
    Image.new("RGB", (90, 50), (80, 10, 10)).save(buffer, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

    workflows: list[dict] = []

    def fake_probe(_url=None):
        return {
            "connected": True,
            "base_url": "http://127.0.0.1:8188",
            "checkpoints": [{"name": "sd_xl_base_1.0.safetensors", "family": "SDXL"}],
            "diffusion_models": [],
            "loras": ["detail_tweaker.safetensors"],
            "vaes": [],
            "clips": [],
        }

    def fake_run(base_url, workflow, output_dir, metadata=None, **_kwargs):
        workflows.append(workflow)
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = f"scene_{len(workflows)}.png"
        Image.new("RGB", (768, 1344), (20, 20, 80)).save(output_dir / filename)
        return {"prompt_id": "reel", "images": [{"filename": filename}], "workflow": workflow}

    def fake_upload(base_url, filename, image_bytes, content_type="image/png"):
        return {"name": filename, "subfolder": "", "type": "input", "filename": filename}

    progress_calls: list[tuple[int, int]] = []

    def fake_render_reel(plan, *, frame_paths, voice_path, music_path, work_dir, output_path):
        assert frame_paths
        assert all(path.is_file() for path in frame_paths)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"fake-mp4-bytes")
        return output_path

    def wrapped_render_plan_frames(plan, output_dir, engine, on_progress=None):
        def capture(index, total, segment):
            progress_calls.append((index, total))
            if on_progress:
                on_progress(index, total, segment)

        return render_plan_frames(plan, output_dir, engine, on_progress=capture)

    monkeypatch.setattr("local_agent.reels.visuals.probe_comfyui", fake_probe)
    monkeypatch.setattr("local_agent.reels.visuals.scan_comfy_assets", fake_probe)
    monkeypatch.setattr("local_agent.reels.visuals.run_workflow", fake_run)
    monkeypatch.setattr("local_agent.reels.visuals.upload_image", fake_upload)
    monkeypatch.setattr("local_agent.reels.visuals.resolve_comfyui_url", lambda url=None: "http://127.0.0.1:8188")
    monkeypatch.setattr("local_agent.reels.pipeline.scan_comfy_assets", fake_probe)
    monkeypatch.setattr("local_agent.reels.pipeline.ffmpeg_available", lambda: True)
    monkeypatch.setattr("local_agent.reels.pipeline.render_reel", fake_render_reel)
    monkeypatch.setattr("local_agent.reels.pipeline.render_plan_frames", wrapped_render_plan_frames)

    response = client.post(
        "/api/reels/generate",
        json={
            "script": SCRIPT,
            "duration_seconds": 15,
            "visual_engine": "comfyui",
            "comfyui_model": "sd_xl_base_1.0.safetensors",
            "comfyui_loras": [{"name": "detail_tweaker.safetensors", "strength_model": 0.75, "strength_clip": 0.7}],
            "visual_denoise": 0.62,
            "visual_style": "clean studio lighting",
            "reference_images": [{"filename": "shot.png", "data_url": data_url}],
            "voice": "auto",
        },
    )
    assert response.status_code == 200
    job_id = response.json()["job_id"]
    deadline = time.time() + 180
    status = {}
    while time.time() < deadline:
        status = client.get(f"/api/reels/jobs/{job_id}").json()
        if status["status"] in {"done", "error"}:
            break
        time.sleep(0.3)
    assert status.get("status") == "done", status.get("error")
    assert workflows
    assert workflows[0]["4"]["class_type"] == "LoadImage"
    assert workflows[0]["6"]["inputs"]["denoise"] == 0.62
    assert workflows[0]["100"]["inputs"]["lora_name"] == "detail_tweaker.safetensors"
    assert "clean studio lighting" in workflows[0]["2"]["inputs"]["text"]
    assert status.get("visual_engine_used") == "comfyui"
    assert progress_calls
    assert progress_calls[0][0] == 1
    assert progress_calls[-1][0] == progress_calls[-1][1]
    video = client.get(f"/api/reels/video/{job_id}")
    assert video.status_code == 200
    assert video.content == b"fake-mp4-bytes"


def _sample_frames() -> list[ReelPhotoFrame]:
    return [
        ReelPhotoFrame(
            index=0,
            text="Stop scrolling — this 30-second trick changes how you plan your day.",
            description="neon alley close-up",
            start_sec=0.0,
            end_sec=3.2,
            visual_prompt="hook shot",
            motion="zoom_in",
            transition="cut",
            is_hook=True,
            captions="Stop scrolling — · this 30-second",
        ),
        ReelPhotoFrame(
            index=1,
            text="Most people start with a huge to-do list and freeze.",
            description="",
            start_sec=3.2,
            end_sec=8.0,
            visual_prompt="overhead list",
            motion="pan_left",
            transition="fade",
            captions="Most people start · with a huge",
        ),
    ]


def test_copy_all_photo_frames_includes_descriptions_timings_and_order() -> None:
    text = format_photo_frames(
        _sample_frames(),
        tone="energetic",
        duration_seconds=30,
        visual_style="cinematic neon",
        hook="Stop scrolling — this 30-second trick changes how you plan your day.",
    )
    assert "Frame count: 2" in text
    assert "## Frame 1 · Hook · 0.0–3.2s" in text
    assert "## Frame 2 · Beat 1 · 3.2–8.0s" in text
    assert "Description: neon alley close-up" in text
    assert "Spoken: Most people start with a huge to-do list and freeze." in text
    assert "Order: 1" in text
    assert "Order: 2" in text
    assert "Reply with one Description line per frame" in text


def test_parse_pasted_frame_descriptions_from_export_json_and_lists() -> None:
    exported = format_photo_frames(_sample_frames(), tone="calm", duration_seconds=15)
    parsed = parse_photo_frame_descriptions(exported, 2)
    assert parsed[0] == "neon alley close-up"
    numbered = parse_photo_frame_descriptions(
        "1. close-up of a phone on a dark desk\n2. overhead paper list with one tiny step",
        2,
    )
    assert numbered == [
        "close-up of a phone on a dark desk",
        "overhead paper list with one tiny step",
    ]
    headed = parse_photo_frame_descriptions(
        "## Frame 1\nDescription: cyan rim light on a planner\n## Frame 2\nDescription: sunlit saved note",
        2,
    )
    assert headed[1] == "sunlit saved note"
    payload = parse_photo_frame_descriptions(
        '{"frames":[{"index":0,"description":"first frame"},{"index":1,"description":"second frame"}]}',
        2,
    )
    assert payload == ["first frame", "second frame"]


def test_generate_and_enhance_photo_frame_text_with_local_llm() -> None:
    captured: dict[str, object] = {}

    class FakeLLM:
        def complete(self, messages, tools=None):  # noqa: ANN001
            captured["messages"] = messages

            class Response:
                content = json.dumps(
                    {
                        "frames": [
                            {"index": 0, "description": "cinematic hook close-up, cyan rim light"},
                            {"index": 1, "description": "overhead desk, one checked task, warm lamp"},
                        ]
                    }
                )
                reasoning = ""

            return Response()

    settings = load_settings()
    generated = generate_photo_frame_texts(
        ReelFrameTextRequest(frames=_sample_frames(), mode="generate", purpose="scene"),
        settings,
        llm=FakeLLM(),  # type: ignore[arg-type]
    )
    assert generated[0]["description"].startswith("cinematic hook")
    assert generated[1]["index"] == 1
    user_prompt = captured["messages"][1]["content"]  # type: ignore[index]
    assert "existing_description" in user_prompt
    enhanced = generate_photo_frame_texts(
        ReelFrameTextRequest(
            frames=_sample_frames(),
            mode="enhance",
            purpose="caption",
            frame_index=0,
        ),
        settings,
        llm=FakeLLM(),  # type: ignore[arg-type]
    )
    assert len(enhanced) == 1
    assert enhanced[0]["index"] == 0
    enhance_prompt = captured["messages"][0]["content"]  # type: ignore[index]
    assert "Refine the existing text" in enhance_prompt
    assert "caption" in enhance_prompt


def test_generate_photo_frame_text_requires_llm_enabled() -> None:
    settings = load_settings()
    with pytest.raises(ValueError, match="Turn on Local LLM"):
        generate_photo_frame_texts(
            ReelFrameTextRequest(frames=_sample_frames(), llm_model="off"),
            settings,
        )


def test_reels_frame_text_endpoints(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    html = client.get("/").text
    js = client.get("/static/reels.js").text
    assert "Copy All Photo Frames" in html
    assert 'id="reels-copy-frames"' in html
    assert 'id="reels-generate-frames"' in html
    assert 'id="reels-enhance-frames"' in html
    assert 'id="reels-bulk-generate"' in html
    assert 'id="reels-bulk-delete"' in html
    assert 'id="reels-frame-paste"' in html
    assert "Apply pasted descriptions" in html
    assert "/api/reels/frames/export" in js
    assert "/api/reels/frames/generate" in js
    assert "/api/reels/frames/parse" in js
    frames = [item.model_dump() for item in _sample_frames()]
    exported = client.post(
        "/api/reels/frames/export",
        json={"frames": frames, "tone": "bold", "duration_seconds": 30},
    )
    assert exported.status_code == 200
    export_text = exported.json()["text"]
    assert "neon alley close-up" in export_text
    parsed = client.post(
        "/api/reels/frames/parse",
        json={"text": export_text, "frame_count": 2},
    )
    assert parsed.status_code == 200
    assert parsed.json()["descriptions"][0] == "neon alley close-up"

    def fake_probe(_settings):
        return {"ok": True, "models": ["qwen2.5:7b"]}

    def fake_generate(request, settings, llm=None):  # noqa: ANN001
        assert request.purpose == "overlay"
        assert settings.model == "mistral:latest"
        return [{"index": 1, "description": "Save this before lunch"}]

    monkeypatch.setattr("local_agent.web.app.probe_server", fake_probe)
    monkeypatch.setattr("local_agent.web.app.generate_photo_frame_texts", fake_generate)
    generated = client.post(
        "/api/reels/frames/generate",
        json={
            "frames": frames,
            "mode": "generate",
            "purpose": "overlay",
            "frame_index": 1,
            "llm_model": "mistral:latest",
        },
    )
    assert generated.status_code == 200
    assert generated.json()["ok"] is True
    assert generated.json()["frames"][0]["description"] == "Save this before lunch"
    disabled = client.post(
        "/api/reels/frames/generate",
        json={"frames": frames, "llm_model": "off"},
    )
    assert disabled.status_code == 400
    offline = client.post(
        "/api/reels/frames/parse",
        json={"text": "no frame markers here", "frame_count": 2},
    )
    assert offline.status_code == 400


def test_reels_detect_ranks_short_vertical_stack(client: TestClient) -> None:
    html = client.get("/").text
    js = client.get("/static/reels.js").text
    assert 'id="reels-load-best"' in html
    assert "Load Best Models" in html
    assert 'id="reels-detect-only"' in html
    assert "Detect only" in html
    assert "Visual generation stack" in html
    assert "Audio stack" in html
    assert 'id="reels-style-heading"' in html
    assert "override or guide the auto-selected models" in html
    assert "/api/reels/detect" in js
    live = client.get("/api/reels/detect?tone=calm&duration_seconds=15")
    assert live.status_code == 200
    payload = live.json()
    assert payload["ok"] is True
    assert payload["recommended"]["visual_engine"] in {"comfyui", "kinetic"}
    assert payload["labels"]["visual"].startswith("Visual Engine:")
    assert payload["labels"]["voice"].startswith("Best local voice:")
    ranked = detect_reel_models(
        tone="energetic",
        duration_seconds=15,
        hardware=None,
        comfy_catalog={
            "connected": True,
            "checkpoints": [
                {"name": "sd_xl_base_1.0.safetensors", "family": "SDXL"},
                {"name": "sdxl_lightning_4step.safetensors", "family": "SDXL"},
                {"name": "v1-5-pruned.safetensors", "family": "SD 1.5"},
            ],
            "diffusion_models": [],
            "loras": ["cinematic_calm.safetensors", "detail_tweaker.safetensors"],
            "vaes": ["sdxl_vae.safetensors"],
            "text_encoders": [],
        },
        llm_probe={"ok": True, "models": ["qwen2.5:3b", "llama3.1:70b", "qwen2.5:7b"]},
        voices=[
            {"id": "native:en-us", "name": "English (America)", "engine": "native", "local": True},
            {"id": "piper:en_US-amy-medium", "name": "Amy · Crisp Female", "engine": "piper", "local": True},
        ],
        comfy_connected=True,
    )
    assert ranked["recommended"]["visual_engine"] == "comfyui"
    assert ranked["recommended"]["comfyui_model"] == "sdxl_lightning_4step.safetensors"
    assert ranked["recommended"]["llm_model"] in {"qwen2.5:7b", "qwen2.5:3b"}
    assert ranked["recommended"]["voice"] == "piper:en_US-amy-medium"
    assert ranked["labels"]["checkpoint"].startswith("Best detected:")
    assert "Why this:" not in ranked["why"]
    assert ranked["why"]
    fallback = detect_reel_models(
        tone="calm",
        duration_seconds=30,
        comfy_catalog={"connected": False, "checkpoints": [], "diffusion_models": [], "loras": []},
        llm_probe={"ok": False, "models": []},
        voices=[],
        comfy_connected=False,
    )
    assert fallback["recommended"]["visual_engine"] == "kinetic"
    assert fallback["statuses"]["visual"] == "fallback"
    assert fallback["statuses"]["llm"] == "not_found"
    assert fallback["statuses"]["checkpoint"] == "not_found"
    assert fallback["statuses"]["clip"] == "not_found"
    assert fallback["statuses"]["vae"] == "not_found"
    assert fallback["recommended"]["llm_model"] == "__not_found__"
    assert fallback["recommended"]["comfyui_model"] == "__not_found__"
    assert fallback["labels"]["clip"] == "Best detected: Not found"
    assert fallback["labels"]["vae"] == "Best detected: Not found"
    assert "checkpoint default" not in fallback["labels"]["clip"]
    assert fallback["recommended"]["voice"] == "silent"
    html = client.get("/").text
    assert "Not found" in html
    assert "Auto checkpoint" in html
    assert "Auto (active local LLM)" in html
