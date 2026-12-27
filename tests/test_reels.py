"""Reels planner, engines, renderer helpers, and API tests."""

from __future__ import annotations

import json
import subprocess
import time
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from local_agent.config import load_settings
from local_agent.reels.models import ReelRequest
from local_agent.reels.music import write_procedural_track
from local_agent.reels.planner import (
    build_caption_chunks,
    plan_reel_heuristic,
    realign_plan_to_audio,
)
from local_agent.reels.renderer import (
    build_final_command,
    build_segment_command,
    ffmpeg_available,
    find_ffmpeg,
    render_reel,
    write_ass_subtitles,
)
from local_agent.reels.tts import SilentTTSEngine, synthesize_plan, wav_duration, write_silent_wav
from local_agent.reels.visuals import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    KineticVisualEngine,
    render_kinetic_frame,
)
from local_agent.web.app import create_app

SCRIPT = (
    "Stop scrolling because this planning trick works. "
    "Most people write a huge list and freeze. "
    "Pick one outcome and take the first tiny step. "
    "Start a ten minute timer and keep moving. "
    "Save this and try it before lunch today."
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
    assert 2.0 <= hook_len <= 3.0
    assert plan.segments[0].start_sec == 0
    assert plan.segments[-1].end_sec == duration
    total = sum(segment.end_sec - segment.start_sec for segment in plan.segments)
    assert abs(total - duration) < 0.02
    for segment in plan.segments[1:]:
        length = segment.end_sec - segment.start_sec
        assert 2.4 <= length <= 4.6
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
    html = client.get("/").text
    assert "Reels Generator" in html
    assert client.get("/static/reels.js").status_code == 200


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
    download = client.get(f"/api/reels/download/{job_id}")
    assert download.status_code == 200
    history = client.get("/api/reels/history").json()
    assert any(item["job_id"] == job_id for item in history["jobs"])
    deleted = client.delete(f"/api/reels/jobs/{job_id}")
    assert deleted.status_code == 200


def test_reels_rejects_empty_script(client: TestClient) -> None:
    response = client.post("/api/reels/plan", json={"script": "   ", "duration_seconds": 30})
    assert response.status_code == 422


def test_write_silent_wav_duration(tmp_path: Path) -> None:
    path = tmp_path / "silent.wav"
    write_silent_wav(path, 1.25)
    assert abs(wav_duration(path) - 1.25) < 0.02
