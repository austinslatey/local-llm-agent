"""Pluggable 9:16 visual engines for reel segments."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from local_agent.comfyui import (
    ComfyUIError,
    build_workflow,
    infer_family,
    pick_unet_assets,
    probe_comfyui,
    resolve_comfyui_url,
    run_workflow,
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

    def available(self) -> bool:
        return True

    def note(self) -> str:
        return "Always available. Pillow renders 1080×1920 kinetic frames with no GPU or API."

    def render_segment(self, segment: ReelSegment, output_path: Path, *, tone: str) -> Path:
        image = render_kinetic_frame(segment, tone=tone)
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
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.fallback = fallback or KineticVisualEngine()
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
        except (ComfyUIError, ValueError, OSError, RuntimeError):
            return self.fallback.render_segment(segment, output_path, tone=tone)

    def _probe(self) -> dict:
        if self._catalog is None:
            try:
                self._catalog = probe_comfyui(self.base_url)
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
            )
        prompt = (
            f"{segment.visual_prompt}, vertical 9:16 composition, {tone} mood, "
            "no text, no watermark, high detail"
        )
        workflow = build_workflow(
            prompt=prompt,
            negative_prompt="text, watermark, logo, blurry, low quality, extra limbs",
            model=model,
            model_type=model_type,
            quality="draft",
            aspect="9:16",
            batch_size=1,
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
            frame = raw.convert("RGB").resize((FRAME_WIDTH, FRAME_HEIGHT), Image.Resampling.LANCZOS)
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
) -> VisualEngine:
    kinetic = KineticVisualEngine()
    requested = (name or "auto").strip().lower()
    if requested == "kinetic":
        return kinetic
    comfy = ComfyUIVisualEngine(base_url=comfyui_url, model=comfyui_model, fallback=kinetic)
    if requested == "comfyui":
        return comfy if comfy.available() else kinetic
    return comfy if comfy.available() else kinetic


def render_plan_frames(
    plan: ReelPlan,
    output_dir: Path,
    engine: VisualEngine,
) -> tuple[list[Path], str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    used = engine.id
    for segment in plan.segments:
        path = output_dir / f"frame_{segment.index:02d}.png"
        engine.render_segment(segment, path, tone=plan.tone)
        if not path.is_file():
            KineticVisualEngine().render_segment(segment, path, tone=plan.tone)
            used = "kinetic"
        paths.append(path)
    return paths, used


def render_kinetic_frame(segment: ReelSegment, *, tone: str = "energetic") -> Image.Image:
    palette = PALETTES.get(tone, PALETTES["energetic"])
    bg, accent, accent2 = palette
    image = Image.new("RGB", (FRAME_WIDTH, FRAME_HEIGHT), bg)
    draw = ImageDraw.Draw(image, "RGBA")
    _paint_gradient(image, bg, accent)
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay, "RGBA")
    seed = (segment.index + 1) * 37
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
    draw = ImageDraw.Draw(image, "RGBA")
    title_font = _font(72 if segment.is_hook else 54)
    body_font = _font(40)
    label = "HOOK" if segment.is_hook else f"BEAT {segment.index:02d}"
    draw.text((80, 120), label, font=_font(28), fill=accent2)
    wrapped = _wrap(segment.text, title_font, 900)
    y = 760 if segment.is_hook else 820
    for line in wrapped[:6]:
        draw.text((80, y), line, font=title_font, fill=(248, 250, 252))
        y += 84 if segment.is_hook else 68
    draw.text((80, 1760), "LOCAL REEL  ·  9:16", font=body_font, fill=(*accent2, 220))
    return image


def _paint_gradient(image: Image.Image, start: tuple[int, int, int], end: tuple[int, int, int]) -> None:
    base = Image.new("RGB", image.size, start)
    wash = Image.new("RGB", image.size, end)
    mask = Image.linear_gradient("L").resize(image.size)
    image.paste(Image.composite(wash, base, mask))


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
        Path("C:/Windows/Fonts/segoeuib.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
        Path("/Library/Fonts/Arial Bold.ttf"),
    ]
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _wrap(text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    words = (text or "").split()
    if not words:
        return [""]
    lines: list[str] = []
    current = words[0]
    dummy = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    for word in words[1:]:
        trial = f"{current} {word}"
        width = dummy.textlength(trial, font=font)
        if width <= max_width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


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
