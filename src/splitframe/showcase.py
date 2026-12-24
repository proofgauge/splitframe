"""Proof sheet and demo GIF showcases."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

from splitframe.fonts import draw_tracked, get_font
from splitframe.models import LAYOUT_INFO, LAYOUTS, SplitSpec
from splitframe.renderer import prepare_sources, render_frame

BG = (9, 11, 16)
CARD = (17, 20, 28)
LINE = (38, 45, 60)
TEXT = (236, 239, 245)
MUTED = (140, 152, 174)
GOLD = (242, 181, 68)


def render_proof_sheet(width: int = 1920, aspect: str = "16:9") -> Image.Image:
    """Render a 3x2 showcase of all six layouts."""
    cols, rows = 3, 2
    margin = int(width * 0.03)
    gap = int(width * 0.016)
    tile_w = (width - 2 * margin - (cols - 1) * gap) // cols
    frame_w = tile_w
    spec0 = SplitSpec(aspect=aspect, width=frame_w)
    fw, fh = spec0.size
    scale = tile_w / fw
    tile_h = round(fh * scale)
    head_h = int(width * 0.046)
    header_h = int(width * 0.105)
    footer_h = int(width * 0.04)
    height = header_h + rows * (head_h + tile_h) + (rows - 1) * gap + footer_h
    sheet = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(sheet)

    unit = width / 1920
    f_title = get_font("sans", int(46 * unit), 750)
    f_sub = get_font("sans", int(21 * unit), 450)
    f_brand = get_font("mono", int(18 * unit), 500)
    x = margin
    y = int(header_h * 0.26)
    draw_tracked(d, (x, y), "splitframe", f_title, TEXT, -0.5 * unit)
    tw = f_title.getlength("splitframe")
    draw_tracked(d, (x + tw + 22 * unit, y + 20 * unit), "v1.0.0  ·  6 BROADCAST LAYOUTS", f_brand, GOLD, 1.6 * unit)
    d.text((x, y + 60 * unit),
           "Documentary multi-panel split-screen, before/after wipe and picture-in-picture compositor.",
           font=f_sub, fill=MUTED)
    d.line((margin, header_h - int(14 * unit), width - margin, header_h - int(14 * unit)), fill=LINE, width=max(1, int(unit)))

    f_idx = get_font("mono", int(17 * unit), 500)
    f_name = get_font("sans", int(19 * unit), 700)
    f_desc = get_font("sans", int(17 * unit), 450)

    for i, layout in enumerate(LAYOUTS):
        r, c = divmod(i, cols)
        tx = margin + c * (tile_w + gap)
        ty = header_h + r * (head_h + tile_h + gap)
        info = LAYOUT_INFO[layout]
        d.rounded_rectangle((tx, ty, tx + tile_w, ty + head_h - int(8 * unit)), radius=int(6 * unit), fill=CARD,
                            outline=LINE, width=1)
        bar_h = head_h - int(8 * unit)
        cy = ty + bar_h * 0.34
        cy2 = ty + bar_h * 0.72
        idx_txt = f"0{i + 1}"
        d.text((tx + 14 * unit, cy), idx_txt, font=f_idx, fill=GOLD, anchor="lm")
        nx = tx + 14 * unit + f_idx.getlength("00") + 14 * unit
        d.text((nx, cy), info["title"].upper(), font=f_name, fill=TEXT, anchor="lm")
        d.text((nx, cy2), info["subtitle"], font=f_desc, fill=MUTED, anchor="lm")

        spec = SplitSpec(layout=layout, aspect=aspect, width=frame_w)
        frame = render_frame(spec, still=True)
        if frame.size != (tile_w, tile_h):
            frame = frame.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        fy = ty + head_h
        sheet.paste(frame, (tx, fy))
        d.rectangle((tx, fy, tx + tile_w - 1, fy + tile_h - 1), outline=LINE, width=1)

    f_foot = get_font("mono", int(16 * unit), 500)
    fy = height - footer_h / 2
    d.text((margin, fy), "proofgauge/splitframe", font=f_foot, fill=MUTED, anchor="lm")
    d.text((width - margin, fy), "CPU-only  ·  NumPy + Pillow + ffmpeg  ·  PNG / GIF / MP4  ·  16:9 · 9:16 · 1:1",
           font=f_foot, fill=MUTED, anchor="rm")
    return sheet


def _caption_bar(frame: Image.Image, text: str) -> Image.Image:
    w, h = frame.size
    img = frame.copy()
    fs = max(12, int(h * 0.036))
    font = get_font("mono", fs, 500)
    d = ImageDraw.Draw(img, "RGBA")
    tw = font.getlength(text)
    pad = fs * 0.7
    x0 = w / 2 - tw / 2 - pad
    x1 = w / 2 + tw / 2 + pad
    y1 = h - int(h * 0.035)
    y0 = y1 - fs * 2.0
    d.rounded_rectangle((x0, y0, x1, y1), radius=fs * 0.4, fill=(8, 10, 14, 215), outline=(255, 255, 255, 40))
    d.text((w / 2, (y0 + y1) / 2), text, font=font, fill=(240, 238, 232, 255), anchor="mm")
    return img


def render_demo_gif(output: str | Path, width: int = 640, fps: int = 10, colors: int = 128) -> Path:
    """Render an animated showcase: before/after wipe, then multi-panel reveals."""
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    segments = [
        ("before-after-wipe", 4.0, "BEFORE / AFTER WIPE"),
        ("side-by-side", 2.2, "SIDE-BY-SIDE"),
        ("diagonal-split", 2.2, "DIAGONAL SPLIT"),
        ("triptych", 2.4, "TRIPTYCH"),
        ("quad-grid", 2.4, "QUAD GRID"),
        ("pip-editorial", 2.4, "PIP EDITORIAL"),
    ]
    frames: list[Image.Image] = []
    fade = max(2, int(fps * 0.3))
    prev_last: Image.Image | None = None
    for layout, dur, cap in segments:
        spec = SplitSpec(layout=layout, width=width, duration=dur, fps=fps, animate=True)
        srcs = prepare_sources(spec)
        seg = []
        for i in range(round(dur * fps)):
            f = render_frame(spec, t=i / fps, sources=srcs)
            seg.append(_caption_bar(f, cap))
        # hold the settled frame briefly
        for _ in range(round(fps * 0.5)):
            seg.append(seg[-1])
        if prev_last is not None:
            for k in range(1, fade + 1):
                frames.append(Image.blend(prev_last, seg[0], k / (fade + 1)))
        frames.extend(seg)
        prev_last = seg[-1]
    for k in range(1, fade + 1):
        frames.append(Image.blend(prev_last, frames[0], k / (fade + 1)))

    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg is required to write the demo GIF.")
    w, h = frames[0].size
    raw = b"".join(f.convert("RGB").tobytes() for f in frames)
    pal = out.with_suffix(".palette.png")
    common = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
    for cmd in (
        [exe, "-y", "-v", "error", *common, "-vf", f"palettegen=stats_mode=diff:max_colors={int(colors)}", str(pal)],
        [exe, "-y", "-v", "error", *common, "-i", str(pal), "-lavfi",
         "paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle", "-loop", "0", str(out)],
    ):
        proc = subprocess.run(cmd, input=raw, capture_output=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.decode("utf-8", "replace")[-800:])
    pal.unlink(missing_ok=True)
    return out
