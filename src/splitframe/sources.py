"""Input sources: still images, video clips (decoded with ffmpeg) and built-in plates."""

from __future__ import annotations

import io
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from splitframe.plates import PLATES, render_plate

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".gif"}


class Source:
    """A panel source that yields an RGB frame for a given time in seconds."""

    def frame(self, t: float) -> Image.Image:  # pragma: no cover - interface
        raise NotImplementedError

    @property
    def is_motion(self) -> bool:
        return False


@dataclass
class ImageSource(Source):
    image: Image.Image

    def frame(self, t: float) -> Image.Image:
        return self.image


class PlateSource(Source):
    def __init__(self, name: str, width: int = 1600, height: int = 1000) -> None:
        self.name = name
        self.image = render_plate(name, width, height)

    def frame(self, t: float) -> Image.Image:
        return self.image


class VideoSource(Source):
    """Decode a clip with ffmpeg into RGB frames (capped for memory safety)."""

    def __init__(self, path: str | Path, fps: float = 30.0, max_side: int = 1920, max_frames: int = 900) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg is required to read video inputs but was not found on PATH.")
        self.path = str(path)
        self.fps = float(fps)
        vf = f"fps={fps},scale='min({max_side},iw)':-2:flags=lanczos"
        probe = subprocess.run(
            [ffmpeg, "-v", "error", "-i", self.path, "-vf", vf, "-frames:v", "1", "-f", "image2pipe",
             "-vcodec", "png", "-"],
            capture_output=True, check=False,
        )
        if probe.returncode != 0 or not probe.stdout:
            raise ValueError(f"Could not decode video input: {self.path}")
        first = Image.open(io.BytesIO(probe.stdout)).convert("RGB")
        w, h = first.size
        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-i", self.path, "-vf", vf, "-frames:v", str(max_frames),
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True, check=False,
        )
        if proc.returncode != 0:
            raise ValueError(f"Could not decode video input: {self.path}: {proc.stderr.decode()[-300:]}")
        n = len(proc.stdout) // (w * h * 3)
        if n == 0:
            self.frames = [first]
        else:
            arr = np.frombuffer(proc.stdout[: n * w * h * 3], dtype=np.uint8).reshape(n, h, w, 3)
            self.frames = [Image.fromarray(arr[i]) for i in range(n)]

    @property
    def is_motion(self) -> bool:
        return len(self.frames) > 1

    def frame(self, t: float) -> Image.Image:
        idx = round(t * self.fps) % len(self.frames)
        return self.frames[idx]


@lru_cache(maxsize=32)
def _load_image(path: str) -> Image.Image:
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def load_source(
    spec: str | Path | Source | Image.Image,
    plate_size: tuple[int, int] = (1600, 1000),
    fps: float = 30.0,
) -> Source:
    """Resolve a source spec: a ``Source``, a PIL image, a plate name, or a file path."""
    if isinstance(spec, Source):
        return spec
    if isinstance(spec, Image.Image):
        return ImageSource(spec.convert("RGB"))
    s = str(spec)
    s = s.removeprefix("plate:")
    if s in PLATES and not Path(s).exists():
        return PlateSource(s, *plate_size)
    p = Path(s)
    if not p.exists():
        raise FileNotFoundError(f"Input not found and not a built-in plate: {spec!r}")
    ext = p.suffix.lower()
    if ext in VIDEO_EXTS:
        if ext == ".gif":
            gif = Image.open(p)
            if getattr(gif, "n_frames", 1) == 1:
                return ImageSource(gif.convert("RGB"))
        return VideoSource(p, fps=fps)
    return ImageSource(_load_image(str(p)))
