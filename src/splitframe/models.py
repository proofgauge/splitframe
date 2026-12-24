"""Specifications, presets and easing curves for splitframe."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

LAYOUTS: tuple[str, ...] = (
    "side-by-side",
    "before-after-wipe",
    "diagonal-split",
    "triptych",
    "quad-grid",
    "pip-editorial",
)

LAYOUT_INFO: dict[str, dict[str, str]] = {
    "side-by-side": {
        "title": "Side-by-Side",
        "subtitle": "Dual comparison · divider rule · corner labels",
        "panels": "2",
    },
    "before-after-wipe": {
        "title": "Before / After Wipe",
        "subtitle": "Sweeping divider handle · glowing hairline · era badges",
        "panels": "2",
    },
    "diagonal-split": {
        "title": "Diagonal Split",
        "subtitle": "Angled dual panel · animated slide-in",
        "panels": "2",
    },
    "triptych": {
        "title": "Triptych",
        "subtitle": "Three-column narrative · staggered reveal",
        "panels": "3",
    },
    "quad-grid": {
        "title": "Quad Grid",
        "subtitle": "2x2 multi-angle grid · synced timecode tags",
        "panels": "4",
    },
    "pip-editorial": {
        "title": "PiP Editorial",
        "subtitle": "Framed inset · drop shadow · callout label",
        "panels": "2",
    },
}

PANEL_COUNT: dict[str, int] = {k: int(v["panels"]) for k, v in LAYOUT_INFO.items()}

DEFAULT_LABELS: dict[str, list[str]] = {
    "side-by-side": ["THEN · 1962", "NOW · 2026"],
    "before-after-wipe": ["BEFORE · 1962", "AFTER · 2026"],
    "diagonal-split": ["SUMMIT RIDGE", "DUNE SEA"],
    "triptych": ["01 · DEPARTURE", "02 · ASCENT", "03 · ARRIVAL"],
    "quad-grid": ["CAM A · RIDGE", "CAM B · FOREST", "CAM C · COAST", "CAM D · CITY"],
    "pip-editorial": ["AERIAL SURVEY · NORTH COVE", "FIG. 2 · 1897 CHART"],
}

ASPECTS: dict[str, tuple[int, int]] = {
    "16:9": (16, 9),
    "9:16": (9, 16),
    "1:1": (1, 1),
    "4:5": (4, 5),
    "4:3": (4, 3),
    "21:9": (21, 9),
}


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else min(x, 1.0)


def linear(t: float) -> float:
    return _clamp01(t)


def ease_in_out_cubic(t: float) -> float:
    t = _clamp01(t)
    return 4 * t**3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def ease_out_cubic(t: float) -> float:
    t = _clamp01(t)
    return 1 - (1 - t) ** 3


def ease_in_cubic(t: float) -> float:
    t = _clamp01(t)
    return t**3


def ease_out_expo(t: float) -> float:
    t = _clamp01(t)
    return 1.0 if t >= 1.0 else 1 - 2 ** (-10 * t)


def ease_in_out_sine(t: float) -> float:
    t = _clamp01(t)
    return -(math.cos(math.pi * t) - 1) / 2


def ease_out_back(t: float) -> float:
    t = _clamp01(t)
    c1 = 1.70158
    c3 = c1 + 1
    return 1 + c3 * (t - 1) ** 3 + c1 * (t - 1) ** 2


EASINGS: dict[str, Callable[[float], float]] = {
    "linear": linear,
    "ease-in-cubic": ease_in_cubic,
    "ease-out-cubic": ease_out_cubic,
    "ease-in-out-cubic": ease_in_out_cubic,
    "ease-in-out-sine": ease_in_out_sine,
    "ease-out-expo": ease_out_expo,
    "ease-out-back": ease_out_back,
}


def get_easing(name: str) -> Callable[[float], float]:
    try:
        return EASINGS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown easing {name!r}. Choose from: {', '.join(EASINGS)}") from exc


def parse_color(value: str | tuple[int, ...] | list[int]) -> tuple[int, int, int]:
    """Parse '#rgb', '#rrggbb' or an (r, g, b) tuple."""
    if isinstance(value, (tuple, list)):
        if len(value) < 3:
            raise ValueError(f"Invalid color: {value!r}")
        return tuple(int(max(0, min(255, v))) for v in value[:3])  # type: ignore[return-value]
    s = str(value).strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        raise ValueError(f"Invalid color: {value!r}")
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError as exc:
        raise ValueError(f"Invalid color: {value!r}") from exc


def resolve_size(aspect: str = "16:9", width: int | None = None, height: int | None = None) -> tuple[int, int]:
    """Resolve output size from an aspect preset and optional width/height."""
    if aspect not in ASPECTS:
        raise ValueError(f"Unknown aspect {aspect!r}. Choose from: {', '.join(ASPECTS)}")
    aw, ah = ASPECTS[aspect]
    if width and height:
        w, h = int(width), int(height)
    elif width:
        w = int(width)
        h = round(w * ah / aw)
    elif height:
        h = int(height)
        w = round(h * aw / ah)
    else:
        base = 1080
        if aw >= ah:
            h = base
            w = round(base * aw / ah)
        else:
            w = base
            h = round(base * ah / aw)
    w -= w % 2
    h -= h % 2
    if w < 64 or h < 64:
        raise ValueError("Output dimensions must be at least 64x64.")
    return w, h


@dataclass
class SplitSpec:
    """Everything needed to render one split-screen composition."""

    layout: str = "side-by-side"
    inputs: list[Any] = field(default_factory=list)
    labels: list[str] | None = None
    aspect: str = "16:9"
    width: int | None = None
    height: int | None = None
    duration: float = 5.0
    fps: int = 30
    ratio: float = 0.5
    border_width: float | None = None
    border_color: str | tuple[int, int, int] = "#0b0d12"
    divider_color: str | tuple[int, int, int] = "#f4efe4"
    accent_color: str | tuple[int, int, int] = "#f2b544"
    easing: str = "ease-in-out-cubic"
    ken_burns: float = 0.06
    animate: bool = True
    show_labels: bool = True
    divider_position: float | None = None
    angle: float = 14.0
    pip_position: str = "bottom-right"
    timecode_start: float = 0.0

    def __post_init__(self) -> None:
        if self.layout not in LAYOUTS:
            raise ValueError(f"Unknown layout {self.layout!r}. Choose from: {', '.join(LAYOUTS)}")
        if self.aspect not in ASPECTS:
            raise ValueError(f"Unknown aspect {self.aspect!r}. Choose from: {', '.join(ASPECTS)}")
        if self.easing not in EASINGS:
            raise ValueError(f"Unknown easing {self.easing!r}. Choose from: {', '.join(EASINGS)}")
        if not 0.15 <= float(self.ratio) <= 0.85:
            raise ValueError("ratio must be between 0.15 and 0.85")
        if self.duration <= 0:
            raise ValueError("duration must be positive")
        if self.fps <= 0:
            raise ValueError("fps must be positive")
        if self.pip_position not in {"bottom-right", "bottom-left", "top-right", "top-left"}:
            raise ValueError("pip_position must be bottom-right, bottom-left, top-right or top-left")

    @property
    def size(self) -> tuple[int, int]:
        return resolve_size(self.aspect, self.width, self.height)

    @property
    def panel_count(self) -> int:
        return PANEL_COUNT[self.layout]

    @property
    def total_frames(self) -> int:
        return max(1, round(self.duration * self.fps))

    def resolved_labels(self) -> list[str]:
        base = list(DEFAULT_LABELS[self.layout])
        if self.labels is None:
            return base
        out = [str(x) for x in self.labels]
        while len(out) < len(base):
            out.append(base[len(out)])
        return out

    def copy(self, **changes: Any) -> SplitSpec:
        return replace(self, **changes)
