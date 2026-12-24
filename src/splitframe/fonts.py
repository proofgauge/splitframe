"""Font resolution and tracked (letter-spaced) text helpers."""

from __future__ import annotations

import contextlib
from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

_G = "/usr/share/fonts/truetype/sand-box/google"

SANS_CANDIDATES = [
    f"{_G}/Inter/Inter-VariableFont_opsz,wght.ttf",
    f"{_G}/Fira Sans/FiraSans-SemiBold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
]

MONO_CANDIDATES = [
    f"{_G}/IBM Plex Mono/IBMPlexMono-Medium.ttf",
    f"{_G}/JetBrains Mono/JetBrainsMono-VariableFont_wght.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "C:/Windows/Fonts/consola.ttf",
]

SERIF_CANDIDATES = [
    f"{_G}/IBM Plex Serif/IBMPlexSerif-SemiBold.ttf",
    f"{_G}/Libre Baskerville/LibreBaskerville-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
    "C:/Windows/Fonts/georgiab.ttf",
]


def _first(paths: list[str]) -> str | None:
    for p in paths:
        if Path(p).exists():
            return p
    return None


@lru_cache(maxsize=256)
def get_font(kind: str = "sans", size: int = 24, weight: int = 600) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Return a font of the requested family, falling back to Pillow's default."""
    size = max(6, int(size))
    paths = {"sans": SANS_CANDIDATES, "mono": MONO_CANDIDATES, "serif": SERIF_CANDIDATES}.get(kind, SANS_CANDIDATES)
    path = _first(paths)
    if path is None:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:  # pragma: no cover - very old Pillow
            return ImageFont.load_default()
    font = ImageFont.truetype(path, size)
    try:
        axes = font.get_variation_axes()
    except (OSError, AttributeError):
        return font
    if axes:
        values = []
        for ax in axes:
            name = ax.get("name", b"")
            if isinstance(name, bytes):
                name = name.decode("ascii", "ignore")
            if name.lower() == "weight":
                values.append(min(max(weight, ax["minimum"]), ax["maximum"]))
            elif name.lower() == "optical size":
                values.append(min(max(size, ax["minimum"]), ax["maximum"]))
            else:
                values.append(ax["default"])
        with contextlib.suppress(OSError, ValueError):
            font.set_variation_by_axes(values)
    return font


def text_width(font, text: str, tracking: float = 0.0) -> float:
    if not text:
        return 0.0
    w = sum(font.getlength(ch) for ch in text)
    return w + tracking * (len(text) - 1)


def draw_tracked(draw, xy: tuple[float, float], text: str, font, fill, tracking: float = 0.0, anchor_x: str = "left") -> float:
    """Draw text with letter spacing. `xy` is the top-left (or top anchor) point. Returns drawn width."""
    width = text_width(font, text, tracking)
    x, y = xy
    if anchor_x == "center":
        x -= width / 2
    elif anchor_x == "right":
        x -= width
    for ch in text:
        draw.text((x, y), ch, font=font, fill=fill)
        x += font.getlength(ch) + tracking
    return width
