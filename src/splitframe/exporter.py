"""Exporters: PNG stills, animated GIF and H.264 MP4."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

from PIL import Image

from splitframe._encoder import frame_pipe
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
        with frame_pipe(
            cmd, (w, h), "RGB", spec.total_frames
        ) as send:
            for frame in iter_frames(spec):
                send(frame)
        return final


def write_gif(spec: SplitSpec, out: Path, gif_fps: int | None = None, max_width: int | None = None) -> Path:
    final = Path(out)
    with staged_output(final) as out:
        exe = _ffmpeg()
        if gif_fps is not None and gif_fps <= 0:
            raise ValueError("gif_fps must be positive")
        if max_width is not None and max_width <= 0:
            raise ValueError("max_width must be positive")

        width, height = spec.size
        w = min(max_width or width, width)
        h = height if w == width else max(1, round(height * w / width))
        total = spec.total_frames
        target = min(spec.fps, gif_fps or 15, 100)
        samples = min(total, max(1, round(total * target / spec.fps)))

        # Store only the sampled frames in the output staging directory. Both
        # FFmpeg passes see identical pixels, without a movie-sized byte string.
        raw = out.parent / "samples.rgb"
        palette = out.parent / "palette.png"
        sources = prepare_sources(spec)
        with raw.open("wb") as stream:
            for index in range(samples):
                source_index = index * total // samples
                frame = render_frame(spec, t=source_index / spec.fps, sources=sources)
                if frame.size != (width, height):
                    raise ValueError(f"Unexpected frame size {frame.size}")
                if w != width:
                    frame = frame.resize((w, h), Image.Resampling.LANCZOS)
                stream.write(frame.convert("RGB").tobytes())

        fps = samples * spec.fps / total
        last_delay = max(1, round(100 * total / spec.fps) - round(100 * (samples - 1) / fps))
        common = [
            exe, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-framerate", f"{fps:.10f}", "-i", str(raw),
        ]
        _run([*common, "-vf", "palettegen=stats_mode=diff:max_colors=256", str(palette)])
        _run([
            *common, "-i", str(palette), "-lavfi",
            "paletteuse=dither=sierra2_4a:diff_mode=rectangle", "-loop", "0",
            "-final_delay", str(last_delay), str(out),
        ])
        return final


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
