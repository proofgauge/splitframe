"""Export, input sources, CLI and studio tests."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from splitframe import SplitSpec, export
from splitframe.cli import main
from splitframe.showcase import render_proof_sheet
from splitframe.sources import ImageSource, VideoSource, load_source
from splitframe.studio import make_server, spec_from_query

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def test_export_png(tmp_path: Path):
    out = export(SplitSpec(layout="triptych", width=320), tmp_path / "a.png")
    assert out.exists()
    with Image.open(out) as image:
        assert image.size == (320, 180)


def test_export_png_at_time(tmp_path: Path):
    out = export(SplitSpec(layout="triptych", width=320), tmp_path / "a.png", time_s=0.0)
    with Image.open(out) as image:
        assert image.size == (320, 180)


@needs_ffmpeg
def test_export_gif(tmp_path: Path):
    out = export(SplitSpec(layout="before-after-wipe", width=320, duration=1.0, fps=8), tmp_path / "a.gif")
    with Image.open(out) as im:
        assert im.size == (320, 180)
        assert getattr(im, "n_frames", 1) >= 6


@needs_ffmpeg
def test_export_mp4(tmp_path: Path):
    out = export(SplitSpec(layout="quad-grid", width=320, duration=1.0, fps=10), tmp_path / "a.mp4")
    assert out.stat().st_size > 1000
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,nb_frames",
         "-of", "csv=p=0", str(out)],
        capture_output=True, text=True, check=True,
    )
    w, h, n = probe.stdout.strip().split(",")
    assert (int(w), int(h)) == (320, 180)
    assert int(n) == 10


def test_export_unsupported(tmp_path: Path):
    with pytest.raises(ValueError):
        export(SplitSpec(), tmp_path / "a.bmp")


def test_image_input(tmp_path: Path):
    p = tmp_path / "red.png"
    Image.new("RGB", (400, 300), (200, 30, 30)).save(p)
    src = load_source(p)
    assert isinstance(src, ImageSource)
    out = export(SplitSpec(layout="side-by-side", width=320, inputs=[str(p), "harbour-2026"], border_width=0),
                 tmp_path / "o.png")
    a = np.asarray(Image.open(out).convert("RGB"))
    assert tuple(a[20, 20]) == (200, 30, 30)


def test_pil_image_input(tmp_path: Path):
    img = Image.new("RGB", (300, 300), (20, 160, 90))
    out = export(SplitSpec(layout="diagonal-split", width=320, inputs=[img]), tmp_path / "o.png")
    assert out.exists()


@needs_ffmpeg
def test_video_input(tmp_path: Path):
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10", "-t", "1",
         "-pix_fmt", "yuv420p", str(clip)],
        check=True,
    )
    src = load_source(clip, fps=10)
    assert isinstance(src, VideoSource)
    assert src.is_motion
    assert src.frame(0.0).size == src.frame(0.5).size
    assert not np.array_equal(np.asarray(src.frame(0.0)), np.asarray(src.frame(0.5)))
    out = export(SplitSpec(layout="pip-editorial", width=320, inputs=[str(clip)], duration=1.0, fps=10),
                 tmp_path / "o.mp4")
    assert out.exists()


def test_missing_input():
    with pytest.raises(FileNotFoundError):
        load_source("does-not-exist.png")


def test_plate_prefix():
    src = load_source("plate:city-night", plate_size=(320, 200))
    assert src.frame(0).size == (320, 200)


def test_proof_sheet():
    sheet = render_proof_sheet(width=960)
    assert sheet.size[0] == 960
    assert sheet.size[1] > 400
    assert np.asarray(sheet).std() > 20


def test_cli_render_png(tmp_path: Path, capsys):
    out = tmp_path / "cli.png"
    rc = main(["render", "-l", "quad-grid", "-o", str(out), "--width", "320", "--labels", "A|B|C|D"])
    assert rc == 0
    with Image.open(out) as image:
        assert image.size == (320, 180)
    assert "wrote" in capsys.readouterr().out


@needs_ffmpeg
def test_cli_render_gif_portrait(tmp_path: Path):
    out = tmp_path / "cli.gif"
    rc = main(["render", "-l", "before-after-wipe", "-o", str(out), "--aspect", "9:16", "--width", "180",
               "--duration", "1", "--fps", "8", "--divider-position", "0.4"])
    assert rc == 0
    with Image.open(out) as image:
        assert image.size == (180, 320)


def test_cli_sheet(tmp_path: Path):
    out = tmp_path / "sheet.png"
    assert main(["sheet", "-o", str(out), "--width", "640"]) == 0
    with Image.open(out) as image:
        assert image.size[0] == 640


def test_cli_layouts(capsys):
    assert main(["layouts"]) == 0
    assert "triptych" in capsys.readouterr().out


def test_cli_error_bad_input(tmp_path: Path, capsys):
    rc = main(["render", "-i", str(tmp_path / "nope.png"), "-o", str(tmp_path / "x.png")])
    assert rc == 2
    assert "error" in capsys.readouterr().err


def test_cli_error_bad_ratio(tmp_path: Path):
    with pytest.raises(SystemExit):
        main(["render", "-l", "bogus"])
    assert main(["render", "--ratio", "0.99", "-o", str(tmp_path / "x.png")]) == 2


@pytest.fixture()
def studio_url():
    server = make_server("127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _get(url: str):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def test_studio_index_and_meta(studio_url):
    status, ctype, body = _get(studio_url + "/")
    assert status == 200 and "text/html" in ctype
    assert b"splitframe studio" in body
    status, ctype, body = _get(studio_url + "/api/meta")
    meta = json.loads(body)
    assert len(meta["layouts"]) == 6
    assert "harbour-1962" in meta["plates"]


def test_studio_preview_png(studio_url, tmp_path: Path):
    status, ctype, body = _get(studio_url + "/api/preview.png?layout=diagonal-split&aspect=1:1&w=320&angle=20")
    assert status == 200 and ctype == "image/png"
    p = tmp_path / "p.png"
    p.write_bytes(body)
    with Image.open(p) as image:
        assert image.size == (320, 320)
    _, _, body = _get(studio_url + "/api/preview.png?layout=triptych&t=0.2&labels=X|Y|Z&in0=city-night")
    assert body[:8] == b"\x89PNG\r\n\x1a\n"


@needs_ffmpeg
def test_studio_export_gif(studio_url, tmp_path: Path):
    status, ctype, body = _get(studio_url + "/api/export.gif?layout=pip-editorial&w=240")
    assert status == 200 and ctype == "image/gif"
    p = tmp_path / "s.gif"
    p.write_bytes(body)
    with Image.open(p) as image:
        assert getattr(image, "n_frames", 1) > 5


def test_studio_404(studio_url):
    with pytest.raises(urllib.error.HTTPError) as ei:
        _get(studio_url + "/nope")
    with ei.value as response:
        assert response.code == 404


def test_spec_from_query():
    spec, t = spec_from_query("layout=quad-grid&ratio=0.6&show_labels=0&ken_burns=0.1&t=1.5")
    assert spec.layout == "quad-grid"
    assert spec.ratio == 0.6
    assert spec.show_labels is False
    assert t == 1.5
    spec, _ = spec_from_query("layout=unknown")
    assert spec.layout == "side-by-side"
