"""Pluggable 9:16 visual engines for reel segments."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from PIL import Image, ImageDraw, ImageFilter

from local_agent.comfyui import (
    ComfyUIError,
    build_workflow,
    infer_family,
    pick_unet_assets,
    probe_comfyui,
    resolve_comfyui_url,
    run_workflow,
    scan_comfy_assets,
    upload_image,
)
from local_agent.reels.models import EngineInfo, ReelPlan, ReelSegment

FRAME_WIDTH = 1080
FRAME_HEIGHT = 1920

PALETTES: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = {
    "energetic": ((12, 18, 32), (255, 92, 64), (45, 212, 191)),
    "educational": ((10, 22, 40), (56, 189, 248), (125, 211, 252)),
    "storytelling": ((24, 16, 28), (244, 114, 182), (251, 191, 36)),
    "bold": ((8, 8, 12), (250, 204, 21), (248, 113, 113)),
    "calm": ((14, 24, 28), (45, 212, 191), (148, 163, 184)),
}


class VisualEngine(Protocol):
    id: str
    name: str
    local: bool

    def available(self) -> bool: ...

    def note(self) -> str: ...

    def render_segment(self, segment: ReelSegment, output_path: Path, *, tone: str) -> Path: ...


class KineticVisualEngine:
    id = "kinetic"
    name = "Kinetic Motion (Offline)"
    local = True

    def __init__(self, *, references: list[Path] | None = None) -> None:
        self.references = list(references or [])

    def available(self) -> bool:
        return True

    def note(self) -> str:
        return "Always available. Pillow renders 1080×1920 kinetic frames with no GPU or API."

    def render_segment(self, segment: ReelSegment, output_path: Path, *, tone: str) -> Path:
        background = None
        source = screenshot_for_segment(self.references, segment.index)
        if source is not None:
            with Image.open(source) as raw:
                background = fit_cover(raw.convert("RGB"), FRAME_WIDTH, FRAME_HEIGHT)
        image = render_kinetic_frame(segment, tone=tone, background=background)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path, format="PNG")
        return output_path


class ComfyUIVisualEngine:
    id = "comfyui"
    name = "ComfyUI (Local GPU)"
    local = True

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        fallback: VisualEngine | None = None,
        loras: list[dict] | None = None,
        denoise: float = 0.6,
        style: str | None = None,
        references: list[Path] | None = None,
        clip: str | None = None,
        vae: str | None = None,
        strict: bool = False,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.fallback = fallback
        self.loras = list(loras or [])
        self.denoise = denoise
        self.style = style
        self.references = list(references or [])
        self.clip = clip
        self.vae = vae
        self.strict = strict
        self.warnings: list[str] = []
        self._catalog: dict | None = None

    def available(self) -> bool:
        catalog = self._probe()
        return bool(catalog.get("connected"))

    def note(self) -> str:
        catalog = self._probe()
        if catalog.get("connected"):
            return f"Local ComfyUI at {catalog.get('base_url')}."
        return str(catalog.get("hint") or catalog.get("error") or "ComfyUI is offline.")

    def render_segment(self, segment: ReelSegment, output_path: Path, *, tone: str) -> Path:
        try:
            return self._render_comfy(segment, output_path, tone=tone)
        except (ComfyUIError, ValueError, OSError, RuntimeError) as exc:
            if self.strict or self.fallback is None:
                raise ComfyUIError(str(exc)) from exc
            self.warnings.append(f"Segment {segment.index} fell back to kinetic frames: {exc}")
            return self.fallback.render_segment(segment, output_path, tone=tone)

    def _probe(self) -> dict:
        if self._catalog is None:
            try:
                live = probe_comfyui(self.base_url)
                scanned = scan_comfy_assets(self.base_url)
                live["vaes"] = list(scanned.get("vaes") or live.get("vaes") or [])
                live["clips"] = list(scanned.get("clips") or live.get("clips") or [])
                live["checkpoints"] = scanned.get("checkpoints") or live.get("checkpoints") or []
                live["diffusion_models"] = scanned.get("diffusion_models") or live.get("diffusion_models") or []
                live["loras"] = scanned.get("loras") or live.get("loras") or []
                self._catalog = live
            except Exception:  # noqa: BLE001 - treat probe failures as offline
                self._catalog = {"connected": False, "hint": "ComfyUI is offline."}
        return self._catalog

    def _render_comfy(self, segment: ReelSegment, output_path: Path, *, tone: str) -> Path:
        catalog = self._probe()
        if not catalog.get("connected"):
            raise ComfyUIError(self.note())
        resolved = resolve_comfyui_url(self.base_url)
        model, model_type = _pick_model(catalog, self.model)
        family = infer_family(model)
        vae = clip = None
        clips: list[str] = []
        if model_type == "unet":
            vae, clip, clips = pick_unet_assets(
                family=family,
                vaes=list(catalog.get("vaes") or []),
                clips=list(catalog.get("clips") or []),
                vae=self.vae,
                clip=self.clip,
            )
        prompt = _segment_prompt(segment, tone=tone, style=self.style)
        source_image = None
        screenshot = screenshot_for_segment(self.references, segment.index)
        if screenshot is not None:
            prepared = output_path.parent / f"ref_{segment.index:02d}.png"
            _prepare_reference_image(screenshot, prepared)
            uploaded = upload_image(resolved, prepared.name, prepared.read_bytes(), "image/png")
            source_image = uploaded["name"]
        workflow = build_workflow(
            prompt=prompt,
            negative_prompt="text, watermark, logo, blurry, low quality, extra limbs",
            model=model,
            model_type=model_type,
            loras=self.loras,
            source_image=source_image,
            quality="draft",
            aspect="9:16",
            batch_size=1,
            denoise=self.denoise if source_image else 1.0,
            vae=vae,
            clip=clip,
            clips=clips,
        )
        tmp_dir = output_path.parent / "comfy"
        result = run_workflow(resolved, workflow, tmp_dir, metadata={"segment": segment.index, "prompt": prompt})
        images = result.get("images") or []
        if not images:
            raise ComfyUIError("ComfyUI returned no image for this segment.")
        source = tmp_dir / str(images[0]["filename"])
        with Image.open(source) as raw:
            frame = fit_cover(raw.convert("RGB"), FRAME_WIDTH, FRAME_HEIGHT)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        frame.save(output_path, format="PNG")
        return output_path


def visual_capabilities(comfyui_url: str | None = None) -> list[EngineInfo]:
    comfy = ComfyUIVisualEngine(base_url=comfyui_url)
    kinetic = KineticVisualEngine()
    return [
        EngineInfo(id="auto", name="Auto (ComfyUI → Kinetic)", local=True, available=True, note="Uses ComfyUI when it is reachable, otherwise kinetic frames."),
        EngineInfo(id=comfy.id, name=comfy.name, local=True, available=comfy.available(), note=comfy.note()),
        EngineInfo(id=kinetic.id, name=kinetic.name, local=True, available=True, note=kinetic.note()),
    ]


def select_visual_engine(
    name: str = "auto",
    *,
    comfyui_url: str | None = None,
    comfyui_model: str | None = None,
    loras: list[dict] | None = None,
    denoise: float = 0.6,
    style: str | None = None,
    references: list[Path] | None = None,
    clip: str | None = None,
    vae: str | None = None,
) -> VisualEngine:
    requested = (name or "auto").strip().lower()
    kinetic = KineticVisualEngine(references=references)
    if requested == "kinetic":
        return kinetic
    comfy = ComfyUIVisualEngine(
        base_url=comfyui_url,
        model=comfyui_model,
        fallback=None if requested == "comfyui" else kinetic,
        loras=loras,
        denoise=denoise,
        style=style,
        references=references,
        clip=clip,
        vae=vae,
        strict=requested == "comfyui",
    )
    if requested == "comfyui":
        return comfy
    return comfy if comfy.available() else kinetic


def render_plan_frames(
    plan: ReelPlan,
    output_dir: Path,
    engine: VisualEngine,
    *,
    on_progress: object | None = None,
) -> tuple[list[Path], str, list[str]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    used = engine.id
    warnings: list[str] = []
    total = max(1, len(plan.segments))
    for offset, segment in enumerate(plan.segments, start=1):
        if callable(on_progress):
            on_progress(offset, total, segment)
        path = output_dir / f"frame_{segment.index:02d}.png"
        engine.render_segment(segment, path, tone=plan.tone)
        if not path.is_file():
            if getattr(engine, "strict", False):
                raise ComfyUIError(f"ComfyUI did not write a frame for segment {segment.index}.")
            KineticVisualEngine().render_segment(segment, path, tone=plan.tone)
            used = "kinetic"
            warnings.append(f"Segment {segment.index} used kinetic frames because no image was written.")
        paths.append(path)
    warnings.extend(list(getattr(engine, "warnings", []) or []))
    if warnings and used == engine.id and engine.id == "comfyui":
        used = "comfyui"
    return paths, used, warnings


def fit_cover(image: Image.Image, width: int, height: int) -> Image.Image:
    """Scale and center-crop an image to width×height without stretching."""
    src_w, src_h = image.size
    if src_w <= 0 or src_h <= 0:
        return Image.new("RGB", (width, height), (8, 10, 16))
    scale = max(width / src_w, height / src_h)
    resized = image.resize(
        (max(1, round(src_w * scale)), max(1, round(src_h * scale))),
        Image.Resampling.LANCZOS,
    )
    left = max(0, (resized.width - width) // 2)
    top = max(0, (resized.height - height) // 2)
    return resized.crop((left, top, left + width, top + height))


def screenshot_for_segment(references: list[Path], index: int) -> Path | None:
    if not references:
        return None
    return references[index % len(references)]


def render_kinetic_frame(
    segment: ReelSegment,
    *,
    tone: str = "energetic",
    background: Image.Image | None = None,
) -> Image.Image:
    palette = PALETTES.get(tone, PALETTES["energetic"])
    bg, accent, accent2 = palette
    if background is not None:
        image = fit_cover(background.convert("RGB"), FRAME_WIDTH, FRAME_HEIGHT)
        wash = Image.new("RGB", image.size, bg)
        image = Image.blend(image, wash, 0.38)
    else:
        image = Image.new("RGB", (FRAME_WIDTH, FRAME_HEIGHT), bg)
        _paint_gradient(image, bg, accent)
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay, "RGBA")
    prompt_seed = sum(ord(char) for char in (segment.visual_prompt or "")[:48])
    seed = (segment.index + 1) * 37 + prompt_seed
    for i in range(7):
        cx = 140 + ((seed * (i + 3)) % 800)
        cy = 220 + ((seed * (i + 5)) % 1400)
        radius = 90 + ((seed + i * 19) % 160)
        color = accent if i % 2 == 0 else accent2
        overlay_draw.ellipse(
            (cx - radius, cy - radius, cx + radius, cy + radius),
            fill=(*color, 38 + (i * 6)),
        )
    bar_y = 160 + (segment.index * 48) % 240
    overlay_draw.rounded_rectangle((72, bar_y, 1008, bar_y + 18), radius=9, fill=(*accent, 160))
    overlay_draw.polygon(
        [(0, 1500), (1080, 1280), (1080, 1920), (0, 1920)],
        fill=(6, 10, 16, 150),
    )
    image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    image = image.filter(ImageFilter.SMOOTH)
    return image


def _paint_gradient(image: Image.Image, start: tuple[int, int, int], end: tuple[int, int, int]) -> None:
    base = Image.new("RGB", image.size, start)
    wash = Image.new("RGB", image.size, end)
    mask = Image.linear_gradient("L").resize(image.size)
    image.paste(Image.composite(wash, base, mask))


def _segment_prompt(segment: ReelSegment, *, tone: str, style: str | None) -> str:
    parts = [
        segment.visual_prompt,
        "vertical 9:16 composition",
        f"{tone} mood",
        "no text, no watermark, high detail",
    ]
    if style:
        parts.insert(1, style)
    return ", ".join(part for part in parts if part)


def _prepare_reference_image(source: Path, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as raw:
        frame = fit_cover(raw.convert("RGB"), 768, 1344)
    frame.save(destination, format="PNG")
    return destination


def _pick_model(catalog: dict, requested: str | None) -> tuple[str, str]:
    if requested:
        for item in catalog.get("diffusion_models") or []:
            name = item.get("name") if isinstance(item, dict) else item
            if name == requested:
                return requested, "unet"
        return requested, "checkpoint"
    checkpoints = catalog.get("checkpoints") or []
    if checkpoints:
        first = checkpoints[0]
        name = first.get("name") if isinstance(first, dict) else str(first)
        return str(name), "checkpoint"
    diffusion = catalog.get("diffusion_models") or []
    if diffusion:
        first = diffusion[0]
        name = first.get("name") if isinstance(first, dict) else str(first)
        return str(name), "unet"
    raise ComfyUIError("ComfyUI is connected but no checkpoint or diffusion model is installed.")
