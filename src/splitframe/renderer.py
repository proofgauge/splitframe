"""Frame renderer for the six split-screen layouts."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from splitframe.fonts import draw_tracked, get_font, text_width
from splitframe.models import SplitSpec, get_easing, parse_color
from splitframe.plates import DEMO_PLATES
from splitframe.sources import Source, load_source

SS = 3  # supersampling factor for masks and vector shapes


# ------------------------------------------------------------------ helpers


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else min(x, hi)


def _seg(p: float, a: float, b: float) -> float:
    """Normalized progress of p within [a, b]."""
    if b <= a:
        return 1.0 if p >= b else 0.0
    return _clamp((p - a) / (b - a))


def _alpha_paste(dst: Image.Image, src: Image.Image, xy: tuple[float, float], alpha: float = 1.0) -> None:
    if alpha <= 0.001:
        return
    if src.mode != "RGBA":
        src = src.convert("RGBA")
    if alpha < 0.999:
        src = src.copy()
        src.putalpha(src.getchannel("A").point(lambda v: int(v * alpha)))
    base = dst.convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    layer.paste(src, (round(xy[0]), round(xy[1])))
    out = Image.alpha_composite(base, layer).convert("RGB")
    dst.paste(out, (0, 0))


def _cover_crop(
    img: Image.Image,
    tw: int,
    th: int,
    zoom: float = 1.0,
    pan: tuple[float, float] = (0.0, 0.0),
    focus: tuple[float, float] = (0.5, 0.5),
) -> Image.Image:
    """Cover-fit img into twxth with optional zoom and pan (pan in fractions of spare room)."""
    iw, ih = img.size
    scale = max(tw / iw, th / ih) * max(zoom, 1.0)
    nw, nh = max(tw, math.ceil(iw * scale)), max(th, math.ceil(ih * scale))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS if scale < 1 else Image.Resampling.BICUBIC)
    spare_x = nw - tw
    spare_y = nh - th
    cx = _clamp(focus[0] + pan[0])
    cy = _clamp(focus[1] + pan[1])
    left = round(spare_x * cx)
    top = round(spare_y * cy)
    return resized.crop((left, top, left + tw, top + th))


def _polygon_mask(size: tuple[int, int], points: list[tuple[float, float]]) -> Image.Image:
    w, h = size
    m = Image.new("L", (w * SS, h * SS), 0)
    d = ImageDraw.Draw(m)
    d.polygon([(x * SS, y * SS) for x, y in points], fill=255)
    return m.resize((w, h), Image.Resampling.LANCZOS)


def _rounded_mask(size: tuple[int, int], radius: float) -> Image.Image:
    w, h = size
    m = Image.new("L", (w * SS, h * SS), 0)
    d = ImageDraw.Draw(m)
    d.rounded_rectangle((0, 0, w * SS - 1, h * SS - 1), radius=radius * SS, fill=255)
    return m.resize((w, h), Image.Resampling.LANCZOS)


def _vertical_gradient(size: tuple[int, int], top_a: int, bottom_a: int, power: float = 1.0) -> Image.Image:
    w, h = size
    t = np.linspace(0, 1, h, dtype=np.float32) ** power
    col = (top_a + (bottom_a - top_a) * t).astype(np.uint8)
    arr = np.repeat(col[:, None], w, axis=1)
    return Image.fromarray(arr, "L")


def _with_alpha(img: Image.Image, mask: Image.Image) -> Image.Image:
    out = img.convert("RGBA")
    out.putalpha(mask)
    return out


# ------------------------------------------------------------------ badges


@dataclass(frozen=True)
class BadgeStyle:
    fill: tuple[int, int, int, int]
    text: tuple[int, int, int, int]
    accent: tuple[int, int, int] | None = None
    outline: tuple[int, int, int, int] | None = None


def _badge(text: str, unit: float, style: BadgeStyle, scale: float = 1.0) -> Image.Image:
    """Render a broadcast label chip as an RGBA image."""
    fs = max(9, round(unit * 0.0245 * scale))
    font = get_font("sans", fs, 650)
    tracking = fs * 0.11
    pad_x = fs * 0.85
    pad_y = fs * 0.52
    accent_w = fs * 0.26 if style.accent else 0
    tw = text_width(font, text, tracking)
    bw = math.ceil(tw + pad_x * 2 + accent_w)
    bh = math.ceil(fs * 1.25 + pad_y * 2)
    img = Image.new("RGBA", (bw * SS, bh * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    r = bh * SS * 0.18
    d.rounded_rectangle((0, 0, bw * SS - 1, bh * SS - 1), radius=r, fill=style.fill,
                        outline=style.outline, width=max(1, SS // 2) if style.outline else 1)
    if style.accent:
        aw = accent_w * SS
        d.rounded_rectangle((0, 0, aw + r, bh * SS - 1), radius=r, fill=(*style.accent, 255))
        d.rectangle((aw, 0, aw + r, bh * SS - 1), fill=style.fill)
    img = img.resize((bw, bh), Image.Resampling.LANCZOS)
    d2 = ImageDraw.Draw(img)
    asc, desc = font.getmetrics()
    ty = (bh - (asc + desc)) / 2
    draw_tracked(d2, (pad_x + accent_w, ty), text, font, style.text, tracking)
    return img


def _timecode(seconds: float, fps: int) -> str:
    fps = max(1, int(fps))
    total_frames = round(seconds * fps)
    ff = total_frames % fps
    s = total_frames // fps
    return f"{s // 3600:02d}:{(s // 60) % 60:02d}:{s % 60:02d}:{ff:02d}"


# ------------------------------------------------------------------ renderer


class _PreparedSources(list[Source]):
    """Share only immutable label artwork within a single prepared composition."""

    def __init__(self, panels: Iterable[Source]) -> None:
        super().__init__(panels)
        self.badge = lru_cache(maxsize=16)(_badge)


class _Ctx:
    def __init__(self, spec: SplitSpec, sources: list[Source]) -> None:
        self.spec = spec
        self.sources = sources
        self.badge = sources.badge if isinstance(sources, _PreparedSources) else _badge
        self.w, self.h = spec.size
        self.unit = min(self.w, self.h)
        self.ease = get_easing(spec.easing)
        bw = spec.border_width
        self.gutter = round(self.unit * 0.009) if bw is None else round(bw)
        self.bg = parse_color(spec.border_color)
        self.divider = parse_color(spec.divider_color)
        self.accent = parse_color(spec.accent_color)
        self.labels = spec.resolved_labels()
        self.portrait = self.h > self.w * 1.15

    def panel(
        self,
        idx: int,
        t: float,
        pw: int,
        ph: int,
        progress: float,
        direction: tuple[float, float] = (1.0, 0.0),
        focus: tuple[float, float] = (0.5, 0.5),
    ) -> Image.Image:
        src = self.sources[idx % len(self.sources)]
        img = src.frame(t)
        kb = max(0.0, float(self.spec.ken_burns))
        zoom = 1.0 + kb * progress
        amp = 0.35 * (kb / 0.06 if kb else 0.0)
        pan = (direction[0] * amp * (progress - 0.5) * 0.5, direction[1] * amp * (progress - 0.5) * 0.5)
        return _cover_crop(img, max(1, pw), max(1, ph), zoom=zoom, pan=pan, focus=focus)

    def progress(self, t: float) -> float:
        if not self.spec.animate:
            return 1.0
        return _clamp(t / max(self.spec.duration, 1e-6))


def prepare_sources(spec: SplitSpec) -> list[Source]:
    """Load the spec inputs (or the built-in demo plates) for a layout."""
    w, h = spec.size
    plate_size = (max(1600, w), max(1000, h))
    inputs = list(spec.inputs) if spec.inputs else list(DEMO_PLATES[spec.layout])
    need = spec.panel_count
    srcs = _PreparedSources(load_source(x, plate_size=plate_size, fps=spec.fps) for x in inputs)
    while len(srcs) < need:
        demo = DEMO_PLATES[spec.layout]
        srcs.append(load_source(demo[len(srcs) % len(demo)], plate_size=plate_size, fps=spec.fps))
    return srcs


def render_frame(
    spec: SplitSpec,
    t: float | None = None,
    sources: list[Source] | None = None,
    still: bool = False,
) -> Image.Image:
    """Render one frame at time t seconds. still=True renders the settled hero frame."""
    srcs = sources if sources is not None else prepare_sources(spec)
    if still or t is None:
        if spec.layout == "before-after-wipe":
            t_eval = spec.duration * 0.9
        else:
            spec = spec.copy(animate=False)
            t_eval = spec.duration
    else:
        t_eval = float(t)
    ctx = _Ctx(spec, srcs)
    fn = {
        "side-by-side": _side_by_side,
        "before-after-wipe": _before_after,
        "diagonal-split": _diagonal,
        "triptych": _triptych,
        "quad-grid": _quad,
        "pip-editorial": _pip,
    }[spec.layout]
    return fn(ctx, t_eval)


# ------------------------------------------------------------------ layouts


def _label_chip(ctx: _Ctx, text: str, scale: float = 1.0) -> Image.Image:
    style = BadgeStyle(
        fill=(10, 12, 17, 205),
        text=(244, 241, 234, 255),
        accent=ctx.accent,
        outline=(255, 255, 255, 38),
    )
    return ctx.badge(text, ctx.unit, style, scale)


def _scrim(img: Image.Image, frac: float, strength: int, top: bool) -> None:
    w, h = img.size
    gh = int(h * frac)
    if gh <= 0:
        return
    g = _vertical_gradient((w, gh), strength, 0) if top else _vertical_gradient((w, gh), 0, strength, power=1.6)
    shade = Image.new("RGB", (w, gh), (0, 0, 0))
    img.paste(shade, (0, 0 if top else h - gh), g)


def _paste_clipped(canvas: Image.Image, img: Image.Image, x: int, y: int, clip: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = clip
    region = canvas.crop(clip)
    region.paste(img, (int(x - x0), int(y - y0)))
    canvas.paste(region, (x0, y0))
    _ = (x1, y1)


def _paste_chip_clipped(
    canvas: Image.Image,
    chip: Image.Image,
    x: float,
    y: float,
    alpha: float,
    clip: tuple[int, int, int, int],
) -> None:
    if alpha <= 0.001:
        return
    x0, y0, _, _ = clip
    region = canvas.crop(clip)
    _alpha_paste(region, chip, (x - x0, y - y0), alpha)
    canvas.paste(region, (x0, y0))


def _side_by_side(ctx: _Ctx, t: float) -> Image.Image:
    spec = ctx.spec
    w, h = ctx.w, ctx.h
    canvas = Image.new("RGB", (w, h), ctx.bg)
    g = ctx.gutter
    p = ctx.progress(t)
    stack = ctx.portrait
    labels = ctx.labels
    if not stack:
        inner = w - g
        lw = round(inner * spec.ratio)
        boxes = [(0, 0, lw, h), (lw + g, 0, w, h)]
    else:
        inner = h - g
        th = round(inner * spec.ratio)
        boxes = [(0, 0, w, th), (0, th + g, w, h)]

    for i, (x0, y0, x1, y1) in enumerate(boxes):
        pw, ph = x1 - x0, y1 - y0
        direction = (-1.0, 0.2) if i == 0 else (1.0, -0.2)
        panel = ctx.panel(i, t, pw, ph, p, direction)
        if spec.show_labels:
            _scrim(panel, 0.30, 140, top=False)
        if spec.animate:
            start = 0.0 if i == 0 else 0.06
            e = ctx.ease(_seg(p, start, 0.32 + start))
        else:
            e = 1.0
        if stack:
            off = round((1 - e) * ph * (-1 if i == 0 else 1))
            _paste_clipped(canvas, panel, x0, y0 + off, (x0, y0, x1, y1))
        else:
            off = round((1 - e) * pw * (-1 if i == 0 else 1))
            _paste_clipped(canvas, panel, x0 + off, y0, (x0, y0, x1, y1))
        if spec.show_labels and labels[i]:
            le = 1.0 if not spec.animate else ctx.ease(_seg(p, 0.26 + i * 0.06, 0.5 + i * 0.06))
            chip = _label_chip(ctx, labels[i], scale=1.15 if stack else 1.0)
            m = int(ctx.unit * 0.045)
            slide = int((1 - le) * chip.height * 0.6)
            _paste_chip_clipped(canvas, chip, x0 + m, y1 - m - chip.height + slide, le, (x0, y0, x1, y1))

    de = 1.0 if not spec.animate else ctx.ease(_seg(p, 0.18, 0.5))
    if g > 0 and de > 0:
        rule_w = max(1.0, ctx.unit * 0.0022)
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)
        col = (*ctx.divider, int(235 * de))
        if not stack:
            cx = (boxes[0][2] + boxes[1][0]) / 2
            half = h * de / 2
            d.rectangle((cx - rule_w / 2, h / 2 - half, cx + rule_w / 2, h / 2 + half), fill=col)
        else:
            cy = (boxes[0][3] + boxes[1][1]) / 2
            half = w * de / 2
            d.rectangle((w / 2 - half, cy - rule_w / 2, w / 2 + half, cy + rule_w / 2), fill=col)
        canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
    return canvas


def wipe_position(spec: SplitSpec, t: float) -> float:
    """Divider position (fraction of width or height) for the before/after wipe at time t."""
    if spec.divider_position is not None:
        return _clamp(spec.divider_position, 0.05, 0.95)
    if not spec.animate:
        return 0.5
    p = _clamp(t / spec.duration)
    e = get_easing(spec.easing)
    if p < 0.42:
        return 0.92 - 0.74 * e(_seg(p, 0.04, 0.42))
    if p < 0.78:
        return 0.18 + 0.40 * e(_seg(p, 0.50, 0.78))
    return 0.58


def _before_after(ctx: _Ctx, t: float) -> Image.Image:
    spec = ctx.spec
    w, h = ctx.w, ctx.h
    p = ctx.progress(t)
    vertical = ctx.portrait
    before = ctx.panel(0, t, w, h, p, (-0.6, 0.0))
    after = ctx.panel(1, t, w, h, p, (0.6, 0.0))
    pos = wipe_position(spec, t)
    canvas = after.copy()
    if vertical:
        cut = pos * h
        canvas.paste(before.crop((0, 0, w, round(cut))), (0, 0))
    else:
        cut = pos * w
        canvas.paste(before.crop((0, 0, round(cut), h)), (0, 0))

    c = cut * SS
    line_w = max(2.0, ctx.unit * 0.0035)
    glow = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
    dg = ImageDraw.Draw(glow)
    gw = line_w * 5
    if vertical:
        dg.rectangle((0, c - gw * SS / 2, w * SS, c + gw * SS / 2), fill=(*ctx.accent, 70))
    else:
        dg.rectangle((c - gw * SS / 2, 0, c + gw * SS / 2, h * SS), fill=(*ctx.accent, 70))
    glow = glow.resize((w, h), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(ctx.unit * 0.007))

    sharp = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
    ds = ImageDraw.Draw(sharp)
    if vertical:
        ds.rectangle((0, c - line_w * SS / 2, w * SS, c + line_w * SS / 2), fill=(*ctx.divider, 255))
    else:
        ds.rectangle((c - line_w * SS / 2, 0, c + line_w * SS / 2, h * SS), fill=(*ctx.divider, 255))
    hr = ctx.unit * 0.036
    hx, hy = (w / 2, cut) if vertical else (cut, h / 2)
    ds.ellipse(((hx - hr) * SS, (hy - hr) * SS, (hx + hr) * SS, (hy + hr) * SS), fill=(12, 14, 20, 238),
               outline=(*ctx.divider, 255), width=max(1, int(line_w * SS * 0.8)))
    ch = hr * 0.40
    cw = max(1, int(line_w * SS * 0.95))
    for sgn in (-1, 1):
        ox = hx + sgn * hr * 0.38
        pts = [(ox - sgn * ch * 0.55, hy - ch), (ox + sgn * ch * 0.55, hy), (ox - sgn * ch * 0.55, hy + ch)]
        if vertical:
            pts = [(hx + (py - hy), hy + (px - hx)) for px, py in pts]
        ds.line([(px * SS, py * SS) for px, py in pts], fill=(*ctx.accent, 255), width=cw, joint="curve")
    sharp = sharp.resize((w, h), Image.Resampling.LANCZOS)
    canvas = Image.alpha_composite(canvas.convert("RGBA"), glow)
    canvas = Image.alpha_composite(canvas, sharp).convert("RGB")

    if spec.show_labels:
        labels = ctx.labels
        m = int(ctx.unit * 0.045)
        le = 1.0 if not spec.animate else ctx.ease(_seg(p, 0.0, 0.18))
        chip_b = _era_badge(ctx, labels[0], "before")
        chip_a = _era_badge(ctx, labels[1], "after")
        _scrim(canvas, 0.24, 120, top=True)
        if not vertical:
            _alpha_paste(canvas, chip_b, (m, m), le)
            _alpha_paste(canvas, chip_a, (w - m - chip_a.width, m), le)
        else:
            _scrim(canvas, 0.16, 120, top=False)
            _alpha_paste(canvas, chip_b, ((w - chip_b.width) / 2, m), le)
            _alpha_paste(canvas, chip_a, ((w - chip_a.width) / 2, h - m - chip_a.height), le)
    return canvas


def _era_badge(ctx: _Ctx, text: str, kind: str) -> Image.Image:
    if kind == "before":
        style = BadgeStyle(fill=(236, 228, 210, 242), text=(40, 32, 24, 255), accent=None)
    else:
        style = BadgeStyle(fill=(12, 14, 20, 222), text=(246, 243, 236, 255), accent=ctx.accent,
                           outline=(255, 255, 255, 40))
    return ctx.badge(text, ctx.unit, style, 1.1 if ctx.portrait else 1.0)


def _diagonal(ctx: _Ctx, t: float) -> Image.Image:
    spec = ctx.spec
    w, h = ctx.w, ctx.h
    p = ctx.progress(t)
    a = ctx.panel(0, t, w, h, p, (-0.8, 0.3))
    b = ctx.panel(1, t, w, h, p, (0.8, -0.3))
    ang = math.radians(_clamp(spec.angle, -35, 35))
    dx = math.tan(ang) * h * (0.6 if ctx.portrait else 1.0)
    center = spec.ratio
    top_x = center * w + dx / 2
    bot_x = center * w - dx / 2
    e = 1.0 if not spec.animate else ctx.ease(_seg(p, 0.0, 0.42))
    shift = (1 - e) * (w - min(top_x, bot_x) + abs(dx) + ctx.gutter * 2 + 4)
    top_x += shift
    bot_x += shift
    g = max(ctx.gutter, 0)
    length = math.hypot(dx, h)
    perp = g * length / max(h, 1) / 2

    mask_b = _polygon_mask((w, h), [(top_x + perp, -2), (w + 2, -2), (w + 2, h + 2), (bot_x + perp, h + 2)])
    canvas = a.copy()
    canvas.paste(b, (0, 0), mask_b)
    if g > 0:
        gap = _polygon_mask(
            (w, h), [(top_x - perp, -2), (top_x + perp, -2), (bot_x + perp, h + 2), (bot_x - perp, h + 2)]
        )
        canvas.paste(Image.new("RGB", (w, h), ctx.bg), (0, 0), gap)
    ov = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    lw = max(1.0, ctx.unit * 0.0018)
    for off in (-perp - lw / 2, perp + lw / 2):
        d.line(((top_x + off) * SS, 0, (bot_x + off) * SS, h * SS), fill=(*ctx.divider, 170), width=int(max(1, lw * SS)))
    ov = ov.resize((w, h), Image.Resampling.LANCZOS)
    canvas = Image.alpha_composite(canvas.convert("RGBA"), ov).convert("RGB")

    if spec.show_labels:
        labels = ctx.labels
        m = int(ctx.unit * 0.05)
        la = 1.0 if not spec.animate else ctx.ease(_seg(p, 0.34, 0.58))
        lb = 1.0 if not spec.animate else ctx.ease(_seg(p, 0.42, 0.66))
        sc = 1.1 if ctx.portrait else 1.0
        chip_a = _label_chip(ctx, labels[0], scale=sc)
        chip_b = _label_chip(ctx, labels[1], scale=sc)
        _scrim(canvas, 0.3, 130, top=False)
        _scrim(canvas, 0.26, 120, top=True)
        _alpha_paste(canvas, chip_a, (m - (1 - la) * m * 1.5, h - m - chip_a.height), la)
        _alpha_paste(canvas, chip_b, (w - m - chip_b.width + (1 - lb) * m * 1.5, m), lb * e)
    return canvas


def _grid_reveal(ctx: _Ctx, p: float, i: int, n: int) -> float:
    if not ctx.spec.animate:
        return 1.0
    start = 0.02 + i * (0.34 / max(n - 1, 1))
    return ctx.ease(_seg(p, start, start + 0.34))


def _triptych(ctx: _Ctx, t: float) -> Image.Image:
    spec = ctx.spec
    w, h = ctx.w, ctx.h
    p = ctx.progress(t)
    g = ctx.gutter
    canvas = Image.new("RGB", (w, h), ctx.bg)
    labels = ctx.labels
    vertical = ctx.portrait
    boxes = []
    if not vertical:
        cw = (w - 2 * g) / 3
        for i in range(3):
            boxes.append((round(i * (cw + g)), 0, round(i * (cw + g) + cw), h))
    else:
        chh = (h - 2 * g) / 3
        for i in range(3):
            boxes.append((0, round(i * (chh + g)), w, round(i * (chh + g) + chh)))
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        pw, ph = x1 - x0, y1 - y0
        panel = ctx.panel(i, t, pw, ph, p, ((i - 1) * 0.8, 0.4 if i % 2 else -0.4))
        if spec.show_labels:
            _scrim(panel, 0.34, 165, top=False)
        e = _grid_reveal(ctx, p, i, 3)
        if e < 0.999:
            panel = Image.blend(Image.new("RGB", panel.size, ctx.bg), panel, e)
        if not vertical:
            off = round((1 - e) * ph * 0.18)
            _paste_clipped(canvas, panel, x0, y0 + off, (x0, y0, x1, y1))
        else:
            off = round((1 - e) * pw * 0.12) * (1 if i % 2 == 0 else -1)
            _paste_clipped(canvas, panel, x0 + off, y0, (x0, y0, x1, y1))
        if spec.show_labels and labels[i]:
            le = 1.0 if not spec.animate else ctx.ease(_seg(p, 0.3 + i * 0.12, 0.55 + i * 0.12))
            chip = _label_chip(ctx, labels[i], scale=0.95 if not vertical else 1.2)
            m = int(ctx.unit * 0.04)
            _paste_chip_clipped(canvas, chip, x0 + m, y1 - m - chip.height + int((1 - le) * chip.height * 0.5), le,
                                (x0, y0, x1, y1))
    return canvas


def _quad(ctx: _Ctx, t: float) -> Image.Image:
    spec = ctx.spec
    w, h = ctx.w, ctx.h
    p = ctx.progress(t)
    g = ctx.gutter
    canvas = Image.new("RGB", (w, h), ctx.bg)
    labels = ctx.labels
    cw = (w - g) / 2
    ch = (h - g) / 2
    boxes = []
    for i in range(4):
        col, row = i % 2, i // 2
        boxes.append((round(col * (cw + g)), round(row * (ch + g)),
                      round(col * (cw + g) + cw), round(row * (ch + g) + ch)))
    dirs = [(-1.0, -0.5), (1.0, -0.5), (-1.0, 0.5), (1.0, 0.5)]
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        pw, ph = x1 - x0, y1 - y0
        panel = ctx.panel(i, t, pw, ph, p, dirs[i])
        _scrim(panel, 0.3, 120, top=True)
        if spec.show_labels:
            _scrim(panel, 0.3, 140, top=False)
        e = _grid_reveal(ctx, p, i, 4)
        if e < 0.999:
            panel = Image.blend(Image.new("RGB", panel.size, ctx.bg), panel, e)
            s = 1.0 + 0.06 * (1 - e)
            zw, zh = int(pw * s), int(ph * s)
            panel = panel.resize((zw, zh), Image.Resampling.BICUBIC).crop(
                ((zw - pw) // 2, (zh - ph) // 2, (zw - pw) // 2 + pw, (zh - ph) // 2 + ph))
        canvas.paste(panel, (x0, y0))
        m = int(ctx.unit * 0.028)
        le = 1.0 if not spec.animate else ctx.ease(_seg(p, 0.34 + i * 0.05, 0.56 + i * 0.05))
        tc = _timecode(spec.timecode_start + t + 3723.0, spec.fps)
        tag = _tc_tag(ctx, tc)
        _paste_chip_clipped(canvas, tag, x1 - m - tag.width, y0 + m, le, (x0, y0, x1, y1))
        if spec.show_labels and labels[i]:
            chip = _label_chip(ctx, labels[i], scale=0.92)
            _paste_chip_clipped(canvas, chip, x0 + m, y1 - m - chip.height, le, (x0, y0, x1, y1))
    if g >= 2:
        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        cx = boxes[0][2] + g / 2
        cy = boxes[0][3] + g / 2
        r = max(2.0, g * 0.9)
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*ctx.accent, 255))
        canvas = Image.alpha_composite(canvas.convert("RGBA"), ov).convert("RGB")
    return canvas


def _tc_tag(ctx: _Ctx, tc: str) -> Image.Image:
    fs = max(8, round(ctx.unit * 0.019))
    font = get_font("mono", fs, 500)
    dot_r = fs * 0.26
    pad_x = fs * 0.6
    pad_y = fs * 0.38
    tw = font.getlength(tc)
    bw = math.ceil(tw + pad_x * 2 + dot_r * 3.2)
    bh = math.ceil(fs * 1.3 + pad_y * 2)
    img = Image.new("RGBA", (bw * SS, bh * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, bw * SS - 1, bh * SS - 1), radius=bh * SS * 0.2, fill=(8, 10, 14, 200),
                        outline=(255, 255, 255, 36), width=max(1, SS // 2))
    cx = (pad_x + dot_r) * SS
    cy = bh * SS / 2
    d.ellipse((cx - dot_r * SS, cy - dot_r * SS, cx + dot_r * SS, cy + dot_r * SS), fill=(232, 62, 54, 255))
    img = img.resize((bw, bh), Image.Resampling.LANCZOS)
    d2 = ImageDraw.Draw(img)
    asc, desc = font.getmetrics()
    d2.text((pad_x + dot_r * 3.2, (bh - (asc + desc)) / 2), tc, font=font, fill=(240, 238, 232, 255))
    return img


def _pip(ctx: _Ctx, t: float) -> Image.Image:
    spec = ctx.spec
    w, h = ctx.w, ctx.h
    p = ctx.progress(t)
    main = ctx.panel(0, t, w, h, p, (0.7, 0.2))
    canvas = main.convert("RGBA")
    if ctx.portrait:
        iw = int(w * 0.62)
    elif w / h > 2.0:
        iw = int(w * 0.30)
    else:
        iw = int(w * 0.36)
    ih = int(iw * 0.66)
    if ih > h * 0.5:
        ih = int(h * 0.5)
        iw = int(ih / 0.66)
    m = int(ctx.unit * 0.055)
    pos = spec.pip_position
    x = w - m - iw if "right" in pos else m
    y = h - m - ih if "bottom" in pos else m
    inset = ctx.panel(1, t, iw, ih, p, (-0.6, 0.3))
    radius = ctx.unit * 0.014
    frame_w = max(2, round(ctx.unit * 0.0045))
    e = 1.0 if not spec.animate else ctx.ease(_seg(p, 0.12, 0.5))
    if e <= 0.001:
        canvas = canvas.convert("RGB")
        if spec.show_labels:
            _pip_main_label(ctx, canvas, p)
        return canvas
    scale = 0.92 + 0.08 * e
    sw, sh = max(2, int(iw * scale)), max(2, int(ih * scale))
    inset_s = inset.resize((sw, sh), Image.Resampling.LANCZOS) if scale < 0.999 else inset
    sx = x + (iw - sw) // 2
    sy = y + (ih - sh) // 2 + int((1 - e) * ctx.unit * 0.04)
    r_s = radius * scale

    pad = int(ctx.unit * 0.06)
    shadow = Image.new("L", (sw + pad * 2, sh + pad * 2), 0)
    sd = ImageDraw.Draw(shadow)
    sd.rounded_rectangle((pad, pad, pad + sw, pad + sh), radius=r_s, fill=int(190 * e))
    shadow = shadow.filter(ImageFilter.GaussianBlur(ctx.unit * 0.018))
    sh_rgba = Image.new("RGBA", shadow.size, (0, 0, 0, 255))
    sh_rgba.putalpha(shadow)
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    layer.paste(sh_rgba, (sx - pad, sy - pad + int(ctx.unit * 0.012)))
    canvas = Image.alpha_composite(canvas, layer)

    outer = Image.new("RGBA", (sw, sh), (*ctx.divider, 255))
    outer.putalpha(_rounded_mask((sw, sh), r_s))
    inner_mask = _rounded_mask((sw - 2 * frame_w, sh - 2 * frame_w), max(1.0, r_s - frame_w))
    content = _with_alpha(inset_s.crop((frame_w, frame_w, sw - frame_w, sh - frame_w)), inner_mask)
    outer.alpha_composite(content, (frame_w, frame_w))
    if e < 0.999:
        outer.putalpha(outer.getchannel("A").point(lambda v: int(v * e)))
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    layer.paste(outer, (sx, sy))
    canvas = Image.alpha_composite(canvas, layer).convert("RGB")

    if spec.show_labels:
        _pip_main_label(ctx, canvas, p)
        labels = ctx.labels
        lc = 1.0 if not spec.animate else ctx.ease(_seg(p, 0.46, 0.7))
        call = ctx.badge(labels[1], ctx.unit, BadgeStyle(fill=(*ctx.accent, 255), text=(20, 16, 8, 255)), 0.95)
        cx = sx + int(ctx.unit * 0.02)
        if cx + call.width > w - m // 2:
            cx = sx + sw - call.width - int(ctx.unit * 0.02)
        cy = sy - call.height + int(call.height * 0.35)
        if cy < 0:
            cy = sy + sh - int(call.height * 0.65)
        _alpha_paste(canvas, call, (cx, cy + int((1 - lc) * call.height * 0.4)), lc * e)
    return canvas


def _pip_main_label(ctx: _Ctx, canvas: Image.Image, p: float) -> None:
    spec = ctx.spec
    w, h = ctx.w, ctx.h
    m = int(ctx.unit * 0.055)
    le_main = 1.0 if not spec.animate else ctx.ease(_seg(p, 0.0, 0.25))
    chip = _label_chip(ctx, ctx.labels[0])
    if "bottom" in spec.pip_position:
        _scrim(canvas, 0.22, 120, top=True)
        _alpha_paste(canvas, chip, (m, m), le_main)
    else:
        _scrim(canvas, 0.22, 120, top=False)
        _alpha_paste(canvas, chip, (m, h - m - chip.height), le_main)
    _ = w
