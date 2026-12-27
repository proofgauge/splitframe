"""Exporters: PNG stills, animated GIF and H.264 MP4."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path

from PIL import Image

from splitframe._encoder import frame_pipe
from splitframe._output import staged_output
from splitframe.models import SplitSpec
from splitframe.renderer import prepare_sources, render_frame
from splitframe.sources import ImageSource, Source, VideoSource


def _destination(spec: SplitSpec, output: str | Path) -> Path:
    final = Path(output)
    if final.is_file():
        for item in getattr(spec, "inputs", ()) or ():
            if isinstance(item, ImageSource):
                item = item.path or item.image
            if isinstance(item, Image.Image):
                item = getattr(item, "filename", None)
            if isinstance(item, VideoSource):
                source = Path(item.path)
            elif isinstance(item, (str, Path)):
                source = Path(str(item).removeprefix("plate:"))
            else:
                continue
            if source.is_file() and source.samefile(final):
                raise ValueError(f"Choose an output different from every panel input: {source}")
    return final


@contextmanager
def _animation_sources(spec: SplitSpec) -> Iterator[list[Source]]:
    with ExitStack() as stack:
        panels = prepare_sources(spec)
        for i, src in enumerate(panels):
            if isinstance(src, VideoSource):
                panels[i] = stack.enter_context(closing(src.reader()))
        yield panels


def iter_frames(spec: SplitSpec) -> Iterator[Image.Image]:
    with _animation_sources(spec) as sources:
        for i in range(spec.total_frames):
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
    final = _destination(spec, out)
    with staged_output(final) as out:
        exe = _ffmpeg()
        w, h = spec.size
        cmd = [exe, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
               "-r", str(spec.fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
        with frame_pipe(
            cmd, (w, h), "RGB", spec.total_frames
        ) as send, closing(iter_frames(spec)) as frames:
            for frame in frames:
                send(frame)
        return final


def _gif_last_delay(samples: int, total: int, fps: int) -> int:
    """Subtract the final encoded timestamp from the intended end, in centiseconds."""
    # FFmpeg rounds positive half ticks up (e.g. 125 ms becomes 13 ticks).
    rate = samples * fps
    end = (200 * samples * total + rate) // (2 * rate)
    last = (200 * (samples - 1) * total + rate) // (2 * rate)
    return max(1, int(end - last))


def write_gif(spec: SplitSpec, out: Path, gif_fps: int | None = None, max_width: int | None = None) -> Path:
    final = _destination(spec, out)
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
        with _animation_sources(spec) as sources, raw.open("wb") as stream:
            for index in range(samples):
                source_index = index * total // samples
                frame = render_frame(spec, t=source_index / spec.fps, sources=sources)
                if frame.size != (width, height):
                    raise ValueError(f"Unexpected frame size {frame.size}")
                if w != width:
                    frame = frame.resize((w, h), Image.Resampling.LANCZOS)
                stream.write(frame.convert("RGB").tobytes())

        fps = samples * spec.fps / total
        last_delay = _gif_last_delay(samples, total, spec.fps)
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
    final = _destination(spec, output)
    ext = final.suffix.lower()
    if ext == ".png":
        with staged_output(final) as out:
            frame = render_frame(spec, still=True) if time_s is None else render_frame(spec, t=time_s)
            frame.save(out, optimize=True)
        return final
    if ext == ".gif":
        return write_gif(spec, final, gif_fps=gif_fps, max_width=max_width)
    if ext in {".mp4", ".mov", ".m4v"}:
        return write_mp4(spec, final)
    raise ValueError(f"Unsupported output format {ext!r}; use .png, .gif or .mp4")
