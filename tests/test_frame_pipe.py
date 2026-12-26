"""Use real subprocesses to exercise flow control and cancellation."""

import subprocess
import sys

import pytest
from PIL import Image

from splitframe._encoder import frame_pipe
from splitframe._output import staged_output


def child(source):
    return [sys.executable, "-c", source]


def test_noisy_encoder_reads_every_frame(tmp_path):
    # A pipe full of diagnostics would deadlock this writer.
    out = tmp_path / "bytes"
    cmd = child(
        "import sys,pathlib; sys.stderr.buffer.write(b'x' * 1048576); "
        "pathlib.Path(sys.argv[1]).write_bytes(sys.stdin.buffer.read())"
    )
    with frame_pipe([*cmd, str(out)], (120, 100), "RGBA", 3) as send:
        for _ in range(3):
            send(Image.new("RGB", (120, 100), (23, 42, 67)))
    assert out.read_bytes() == bytes((23, 42, 67, 255)) * 36000


def test_cancelled_render_reaps_child_and_preserves_destination(tmp_path, monkeypatch):
    out = tmp_path / "approved.mp4"
    out.write_bytes(b"approved")
    children = []
    spawn = subprocess.Popen

    def record(*args, **kwargs):
        proc = spawn(*args, **kwargs)
        children.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", record)
    with pytest.raises(KeyboardInterrupt), staged_output(out) as stage:
        stage.write_bytes(b"partial")
        with frame_pipe(child("import time;time.sleep(30)"), (4, 2), "RGB") as send:
            send(Image.new("RGB", (4, 2)))
            raise KeyboardInterrupt
    assert len(children) == 1 and children[0].poll() is not None
    assert out.read_bytes() == b"approved"
    assert list(tmp_path.iterdir()) == [out]


@pytest.mark.parametrize("count", [0, 1, 3])
def test_incomplete_or_extra_frame_count(count):
    with (
        pytest.raises(ValueError, match="expected 2"),
        frame_pipe(child("import sys;sys.stdin.buffer.read()"), (4, 2), "RGB", 2) as send,
    ):
        for _ in range(count):
            send(Image.new("RGB", (4, 2)))


def test_reject_same_byte_size_wrong_dimensions():
    with (
        pytest.raises(ValueError, match="Frame 1"),
        frame_pipe(child("import sys;sys.stdin.buffer.read()"), (4, 2), "RGB") as send,
    ):
        send(Image.new("RGB", (2, 4)))


def test_report_bounded_failure_tail():
    cmd = child("import sys;sys.stdin.buffer.read();sys.stderr.write('x'*8192+'disk full');sys.exit(2)")
    with pytest.raises(RuntimeError, match="disk full") as info, frame_pipe(cmd, (2, 2), "RGB") as send:
        send(Image.new("RGB", (2, 2)))
    assert len(str(info.value)) < 2300


def test_sampled_gif_matches_duration_and_releases_scratch(tmp_path, monkeypatch):
    from PIL import ImageSequence

    from splitframe import exporter
    from splitframe.models import SplitSpec

    spec = SplitSpec(width=320, height=180, fps=24, duration=1)
    times = []
    monkeypatch.setattr(exporter, "prepare_sources", lambda spec: [])

    def render(spec, t, sources):
        times.append(t)
        return Image.new("RGB", spec.size, (len(times) * 15, 0, 0))

    monkeypatch.setattr(exporter, "render_frame", render)
    out = tmp_path / "preview.gif"
    exporter.write_gif(spec, out, gif_fps=10, max_width=160)
    assert len(times) == 10
    assert list(tmp_path.iterdir()) == [out]
    with Image.open(out) as result:
        assert result.size == (160, 90)
        assert result.n_frames == 10
        assert sum(frame.info["duration"] for frame in ImageSequence.Iterator(result)) == 1000


@pytest.mark.parametrize("argument", ["max_width", "gif_fps"])
def test_invalid_gif_options_keep_previous_file(tmp_path, argument):
    from splitframe.exporter import write_gif
    from splitframe.models import SplitSpec

    out = tmp_path / "preview.gif"
    out.write_bytes(b"existing")
    with pytest.raises(ValueError, match=argument):
        write_gif(SplitSpec(), out, **{argument: 0})
    assert out.read_bytes() == b"existing"
