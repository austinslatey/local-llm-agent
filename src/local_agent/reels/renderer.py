"""FFmpeg compositor for 1080×1920 TikTok / Reels MP4 output."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from local_agent.reels.models import ReelPlan
from local_agent.reels.tts import CREATE_NO_WINDOW
from local_agent.reels.visuals import FRAME_HEIGHT, FRAME_WIDTH

FPS = 30
FFMPEG_MISSING = (
    "FFmpeg was not found. Install FFmpeg and make sure `ffmpeg` is on PATH, "
    "then generate the reel again. On Windows you can download a build from "
    "https://www.gyan.dev/ffmpeg/builds/ and add the bin folder to PATH."
)


class RenderError(RuntimeError):
    """Raised when the reel cannot be encoded."""


def find_ffmpeg() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
    except ImportError:
        return None
    try:
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001 - optional helper
        return None


def ffmpeg_available() -> bool:
    return find_ffmpeg() is not None


def write_ass_subtitles(plan: ReelPlan, output_path: Path) -> Path:
    """Write a TikTok-style ASS file with bold captions in the lower-third safe zone."""
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "PlayResX: 1080",
        "PlayResY: 1920",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Caption,Arial,64,&H00FFFFFF,&H0000FFFF,&H00101010,&H80000000,-1,0,0,0,100,100,0,0,1,6,0,2,70,70,280,1",
        "Style: Hook,Arial,78,&H0000F0FF,&H0000FFFF,&H00101010,&H80000000,-1,0,0,0,100,100,0,0,1,7,0,8,70,70,220,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    hook_end = min(2.5, plan.segments[0].end_sec if plan.segments else 2.5)
    lines.append(
        f"Dialogue: 0,{_ass_time(0)},{_ass_time(hook_end)},Hook,,0,0,0,,{_ass_escape(plan.hook_text)}"
    )
    for segment in plan.segments:
        chunks = segment.caption_chunks or []
        if not chunks:
            lines.append(
                "Dialogue: 0,"
                f"{_ass_time(segment.start_sec)},{_ass_time(segment.end_sec)},Caption,,0,0,0,,"
                f"{_ass_escape(segment.text)}"
            )
            continue
        for chunk in chunks:
            text = _highlight_ass(chunk.text, chunk.highlight_word)
            lines.append(
                "Dialogue: 0,"
                f"{_ass_time(chunk.start_sec)},{_ass_time(chunk.end_sec)},Caption,,0,0,0,,{text}"
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def build_segment_command(
    ffmpeg: str,
    image_path: Path,
    output_path: Path,
    *,
    duration: float,
    motion: str,
    transition: str = "cut",
) -> list[str]:
    frames = max(1, int(round(duration * FPS)))
    zoom = _zoompan_expr(motion, frames)
    fade = ""
    if transition != "cut" and duration > 0.4:
        fade_dur = 0.12
        fade = f",fade=t=in:st=0:d={fade_dur},fade=t=out:st={max(0.0, duration - fade_dur):.3f}:d={fade_dur}"
    vf = (
        f"scale={FRAME_WIDTH}:{FRAME_HEIGHT}:force_original_aspect_ratio=increase,"
        f"crop={FRAME_WIDTH}:{FRAME_HEIGHT},"
        f"zoompan={zoom}:d={frames}:s={FRAME_WIDTH}x{FRAME_HEIGHT}:fps={FPS},"
        f"setsar=1,format=yuv420p{fade}"
    )
    return [
        ffmpeg,
        "-y",
        "-loop",
        "1",
        "-i",
        str(image_path),
        "-vf",
        vf,
        "-t",
        f"{duration:.3f}",
        "-r",
        str(FPS),
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(output_path),
    ]


def build_concat_command(ffmpeg: str, list_path: Path, output_path: Path) -> list[str]:
    return [
        ffmpeg,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_path),
        "-c",
        "copy",
        str(output_path),
    ]


def build_final_command(
    ffmpeg: str,
    *,
    video_path: Path,
    voice_path: Path,
    music_path: Path | None,
    ass_path: Path | None,
    output_path: Path,
    duration: float,
    burn_ass: bool,
    hook_text: str,
) -> list[str]:
    command = [ffmpeg, "-y", "-i", str(video_path), "-i", str(voice_path)]
    if music_path is not None:
        command.extend(["-i", str(music_path)])
    filters: list[str] = []
    video_label = "0:v"
    if burn_ass and ass_path is not None:
        escaped = _ffmpeg_filter_path(ass_path)
        filters.append(f"[0:v]ass='{escaped}'[captioned]")
        video_label = "captioned"
    elif hook_text:
        hook = _drawtext_escape(hook_text)
        filters.append(
            "[0:v]drawtext="
            f"text='{hook}':fontcolor=yellow:fontsize=64:borderw=4:bordercolor=black:"
            "x=(w-text_w)/2:y=220:enable='lt(t,2.5)'[hooked]"
        )
        video_label = "hooked"
        # Captions without libass: overlay the first caption line as a stable lower-third.
        filters.append(
            f"[{video_label}]drawtext=text='{_drawtext_escape(' ')}':fontsize=2[vout]"
        )
        video_label = "vout"
    if music_path is not None:
        filters.append("[1:a]volume=1.0[voice]")
        filters.append("[2:a]volume=0.18[bed]")
        filters.append("[voice][bed]amix=inputs=2:duration=first:dropout_transition=0,alimiter=limit=0.95[aout]")
        audio_map = "[aout]"
    else:
        audio_map = "1:a"
    if filters:
        command.extend(["-filter_complex", ";".join(filters)])
        command.extend(["-map", f"[{video_label}]" if video_label != "0:v" else "0:v"])
        command.extend(["-map", audio_map])
    else:
        command.extend(["-map", "0:v", "-map", audio_map])
    command.extend(
        [
            "-t",
            f"{duration:.3f}",
            "-r",
            str(FPS),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    return command


def render_reel(
    plan: ReelPlan,
    *,
    frame_paths: list[Path],
    voice_path: Path,
    music_path: Path | None,
    work_dir: Path,
    output_path: Path,
) -> Path:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RenderError(FFMPEG_MISSING)
    if len(frame_paths) != len(plan.segments):
        raise RenderError("Each segment needs a matching visual frame.")
    work_dir.mkdir(parents=True, exist_ok=True)
    clip_paths: list[Path] = []
    for segment, frame in zip(plan.segments, frame_paths, strict=True):
        clip = work_dir / f"clip_{segment.index:02d}.mp4"
        duration = max(0.4, segment.end_sec - segment.start_sec)
        _run(
            build_segment_command(
                ffmpeg,
                frame,
                clip,
                duration=duration,
                motion=segment.motion,
                transition=segment.transition,
            )
        )
        clip_paths.append(clip)
    concat_list = work_dir / "concat.txt"
    concat_list.write_text("".join(f"file '{path.as_posix()}'\n" for path in clip_paths), encoding="utf-8")
    silent_video = work_dir / "video_silent.mp4"
    _run(build_concat_command(ffmpeg, concat_list, silent_video))
    ass_path = write_ass_subtitles(plan, work_dir / "captions.ass")
    burn_ass = _ffmpeg_has_filter(ffmpeg, "ass") or _ffmpeg_has_filter(ffmpeg, "subtitles")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = build_final_command(
        ffmpeg,
        video_path=silent_video,
        voice_path=voice_path,
        music_path=music_path,
        ass_path=ass_path,
        output_path=output_path,
        duration=float(plan.target_duration),
        burn_ass=burn_ass,
        hook_text=plan.hook_text,
    )
    try:
        _run(command)
    except RenderError:
        if burn_ass:
            fallback = build_final_command(
                ffmpeg,
                video_path=silent_video,
                voice_path=voice_path,
                music_path=music_path,
                ass_path=ass_path,
                output_path=output_path,
                duration=float(plan.target_duration),
                burn_ass=False,
                hook_text=plan.hook_text,
            )
            _run(fallback)
        else:
            raise
    if not output_path.is_file() or output_path.stat().st_size < 1000:
        raise RenderError("FFmpeg finished without writing a usable MP4.")
    return output_path


def _zoompan_expr(motion: str, frames: int) -> str:
    last = max(1, frames - 1)
    if motion == "zoom_out":
        return "z='if(eq(on,1),1.18,max(1.0,zoom-0.0016))':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    if motion == "pan_left":
        return f"z='1.14':x='(iw-iw/zoom)*(1-on/{last})':y='ih/2-(ih/zoom/2)'"
    if motion == "pan_right":
        return f"z='1.14':x='(iw-iw/zoom)*on/{last}':y='ih/2-(ih/zoom/2)'"
    if motion == "punch_zoom":
        return "z='min(1.0+0.0045*on,1.28)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    return "z='min(1.0+0.0018*on,1.18)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"


def _ass_time(seconds: float) -> str:
    total = max(0.0, seconds)
    hours = int(total // 3600)
    minutes = int((total % 3600) // 60)
    secs = total % 60
    return f"{hours}:{minutes:02d}:{secs:05.2f}"


def _ass_escape(text: str) -> str:
    return (text or "").replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}").replace("\n", r"\N")


def _highlight_ass(text: str, highlight: str) -> str:
    escaped = _ass_escape(text)
    word = _ass_escape(highlight)
    if word and word in escaped:
        return escaped.replace(word, r"{\c&H0000F0FF&}" + word + r"{\c&H00FFFFFF&}", 1)
    return escaped


def _ffmpeg_filter_path(path: Path) -> str:
    value = path.resolve().as_posix().replace("\\", "/").replace(":", r"\:").replace("'", r"\'")
    return value


def _drawtext_escape(text: str) -> str:
    return (text or "").replace("\\", r"\\").replace(":", r"\:").replace("'", r"\'")[:80]


def _ffmpeg_has_filter(ffmpeg: str, name: str) -> bool:
    completed = subprocess.run(
        [ffmpeg, "-hide_banner", "-filters"],
        capture_output=True,
        check=False,
        **_kwargs(),
    )
    blob = (completed.stdout or b"") + (completed.stderr or b"")
    return f" {name} " in blob.decode("utf-8", "replace")


def _run(command: list[str]) -> None:
    completed = subprocess.run(command, capture_output=True, check=False, **_kwargs())
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or b"").decode("utf-8", "replace").strip()
        tail = detail[-1200:] if detail else "FFmpeg failed."
        raise RenderError(tail)


def _kwargs() -> dict[str, object]:
    kwargs: dict[str, object] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = CREATE_NO_WINDOW
    return kwargs
