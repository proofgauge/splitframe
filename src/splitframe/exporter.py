"""Exporters: PNG stills, animated GIF and H.264 MP4."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

from PIL import Image

from splitframe._output import staged_output
from splitframe.models import SplitSpec
from splitframe.renderer import prepare_sources, render_frame


def iter_frames(spec: SplitSpec) -> Iterator[Image.Image]:
    sources = prepare_sources(spec)
    total = spec.total_frames
    for i in range(total):
        yield render_frame(spec, t=i / float(spec.fps), sources=sources)


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg is required for GIF/MP4 export but was not found on PATH.")
    return exe


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.decode('utf-8', 'replace')[-800:]}")


def write_mp4(spec: SplitSpec, out: Path, crf: int = 17) -> Path:
    final = Path(out)
    with staged_output(final) as out:
        exe = _ffmpeg()
        w, h = spec.size
        cmd = [exe, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
               "-r", str(spec.fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for frame in iter_frames(spec):
                proc.stdin.write(frame.convert("RGB").tobytes())
        finally:
            proc.stdin.close()
        err = proc.stderr.read() if proc.stderr else b""
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {err.decode('utf-8', 'replace')[-800:]}")
        return final


def write_gif(spec: SplitSpec, out: Path, gif_fps: int | None = None, max_width: int | None = None) -> Path:
    final = Path(out)
    with staged_output(final) as out:
        exe = _ffmpeg()
        frames = [f.convert("RGB") for f in iter_frames(spec)]
        src_fps = spec.fps
        target_fps = gif_fps or min(src_fps, 15)
        step = max(1, round(src_fps / target_fps))
        frames = frames[::step]
        if len(frames) == 1:
            frames = frames * 2
        w, h = frames[0].size
        if max_width and w > max_width:
            nh = round(h * max_width / w)
            nh -= nh % 2
            frames = [f.resize((max_width, nh), Image.Resampling.LANCZOS) for f in frames]
            w, h = frames[0].size
        tmp = out.with_suffix(".palette.png")
        raw = b"".join(f.tobytes() for f in frames)
        fps = src_fps / step
        common = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:.4f}", "-i", "-"]
        _run_stdin([exe, "-y", "-v", "error", *common, "-vf", "palettegen=stats_mode=diff:max_colors=256", str(tmp)], raw)
        _run_stdin(
            [exe, "-y", "-v", "error", *common, "-i", str(tmp), "-lavfi",
             "paletteuse=dither=sierra2_4a:diff_mode=rectangle", "-loop", "0", str(out)],
            raw,
        )
        tmp.unlink(missing_ok=True)
        return final


def _run_stdin(cmd: list[str], data: bytes) -> None:
    proc = subprocess.run(cmd, input=data, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.decode('utf-8', 'replace')[-800:]}")


def export(
    spec: SplitSpec,
    output: str | Path,
    time_s: float | None = None,
    gif_fps: int | None = None,
    max_width: int | None = None,
) -> Path:
    """Export a composition to PNG (still), GIF or MP4 based on the output extension."""
    final = Path(output)
    with staged_output(final) as out:
        ext = out.suffix.lower()
        if ext == ".png":
            frame = render_frame(spec, still=True) if time_s is None else render_frame(spec, t=time_s)
            frame.save(out, optimize=True)
        elif ext == ".gif":
            write_gif(spec, out, gif_fps=gif_fps, max_width=max_width)
        elif ext in {".mp4", ".mov", ".m4v"}:
            write_mp4(spec, out)
        else:
            raise ValueError(f"Unsupported output format {ext!r}; use .png, .gif or .mp4")
        return final
