"""Input sources: still images, video clips (decoded with ffmpeg) and built-in plates."""

from __future__ import annotations

import io
import math
import shutil
import subprocess
import tempfile
from collections.abc import Generator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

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
    path: Path | None = None

    def frame(self, t: float) -> Image.Image:
        return self.image


class PlateSource(Source):
    def __init__(self, name: str, width: int = 1600, height: int = 1000) -> None:
        self.name = name
        self.image = render_plate(name, width, height)

    def frame(self, t: float) -> Image.Image:
        return self.image


class VideoSource(Source):
    """Read sampled frames in display order. Only an explicit cap shortens a clip."""

    def __init__(
        self, path: str | Path, fps: float = 30.0, max_side: int = 1920, max_frames: int | None = None
    ) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg is required to read video inputs but was not found on PATH.")
        self.path = str(Path(path).absolute())
        self.fps = float(fps)
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Video fps must be positive and finite")
        if not isinstance(max_side, int) or max_side < 1:
            raise ValueError("max_side must be a positive integer")
        if max_frames is not None and (not isinstance(max_frames, int) or max_frames < 1):
            raise ValueError("max_frames must be a positive integer")

        vf = f"fps={self.fps},scale='min({max_side},iw)':-2:flags=lanczos"
        command = [ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", self.path, "-an", "-vf", vf]
        # Obtain the actual post-filter size, including rotation, rounding and scaling.
        probe = subprocess.run(
            [*command, "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
            capture_output=True, check=False,
        )
        if probe.returncode or not probe.stdout:
            raise ValueError(f"Could not decode video input: {self.path}")
        with Image.open(io.BytesIO(probe.stdout)) as first:
            self.size = first.size
        if max_frames is not None:
            command += ["-frames:v", str(max_frames)]
        self._command = [*command, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]

    def _decode(self) -> Generator[bytes, None, None]:
        """Bound memory to the current frame and keep diagnostics off the pixel pipe."""
        frame_size = self.size[0] * self.size[1] * 3
        with tempfile.TemporaryFile() as errors:
            proc = subprocess.Popen(self._command, stdout=subprocess.PIPE, stderr=errors)
            assert proc.stdout is not None
            try:
                while True:
                    raw = proc.stdout.read(frame_size)
                    if not raw:
                        break
                    if len(raw) != frame_size:
                        raise ValueError(f"Incomplete RGB frame in {self.path}")
                    yield raw
                if proc.wait():
                    errors.seek(max(0, errors.seek(0, 2) - 2048))
                    detail = errors.read().decode("utf-8", "replace")
                    raise ValueError(f"Could not decode video input: {self.path}: {detail}")
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.stdout.close()
                proc.wait()

    @property
    def frames(self) -> list[Image.Image]:
        """Materialize a list only for callers explicitly requesting the entire clip."""
        with closing(self._decode()) as stream:
            return [Image.frombytes("RGB", self.size, raw) for raw in stream]

    @property
    def is_motion(self) -> bool:
        with closing(self._decode()) as stream:
            next(stream, None)
            return next(stream, None) is not None

    def frame(self, t: float) -> Image.Image:
        with closing(self.reader()) as reader:
            return reader.frame(t)

    def reader(self) -> _VideoReader:
        """An independent sequential reader. Call close() when finished."""
        return _VideoReader(self)


class _VideoReader(Source):
    """Keep one decoder per active panel and loop only after a clean end of input."""

    def __init__(self, video: VideoSource):
        self.video = video
        self._count: int | None = None
        self._index = -1
        self._raw = b""
        self._stream = video._decode()

    def close(self) -> None:
        self._stream.close()

    def _rewind(self) -> None:
        self.close()
        self._stream = self.video._decode()
        self._index = -1
        self._raw = b""

    @property
    def is_motion(self) -> bool:
        return self.video.is_motion

    def frame(self, t: float) -> Image.Image:
        position = t * self.video.fps
        if not math.isfinite(position):
            raise ValueError("Video time must be finite")
        target = round(position)
        if target < 0 and self._count is None:
            with closing(self.video._decode()) as stream:
                self._count = sum(1 for _ in stream)
            if not self._count:
                raise ValueError(f"No video frames in {self.video.path}")
        if self._count:
            target %= self._count
        if target < self._index:
            self._rewind()
        while self._index < target:
            raw = next(self._stream, None)
            if raw is None:
                if self._index < 0 or self._count is not None:
                    raise ValueError(f"Missing video frames in {self.video.path}")
                self._count = self._index + 1
                target %= self._count
                self._rewind()
                continue
            self._index += 1
            self._raw = raw
        return Image.frombytes("RGB", self.video.size, self._raw)


def _load_image(path: str) -> Image.Image:
    # Re-open at the start of each composition. Another export may have replaced
    # the file since the previous render at the same path.
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def load_source(
    spec: str | Path | Source | Image.Image,
    plate_size: tuple[int, int] = (1600, 1000),
    fps: float = 30.0,
) -> Source:
    """Resolve a source spec: a ``Source``, a PIL image, a plate name, or a file path."""
    if isinstance(spec, Source):
        return spec
    if isinstance(spec, Image.Image):
        name = getattr(spec, "filename", None)
        return ImageSource(spec.convert("RGB"), Path(name).absolute() if name else None)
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
            with Image.open(p) as gif:
                if getattr(gif, "n_frames", 1) == 1:
                    return ImageSource(gif.convert("RGB"), p.absolute())
        return VideoSource(p, fps=fps)
    return ImageSource(_load_image(str(p)), p.absolute())
