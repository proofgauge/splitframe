"""Video input order, resource lifetime and delivery safety."""

from __future__ import annotations

import shutil
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
from PIL import Image

from splitframe import SplitSpec, cli, export, exporter, showcase
from splitframe.sources import VideoSource, load_source

ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
red = (255, 0, 0)
blue = (0, 0, 255)


def make_clip(path, first=2, last=2):
    data = bytes(red) * (32 * 18 * first) + bytes(blue) * (32 * 18 * last)
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "32x18",
            "-framerate",
            "30",
            "-i",
            "-",
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "bgr0",
            str(path),
        ],
        input=data,
        check=True,
    )
    return path


@ffmpeg
def test_sample_after_900_frames_then_loop_at_true_end(tmp_path):
    clip = VideoSource(make_clip(tmp_path / "clip.mkv", first=900, last=30))
    assert clip.frame(30).getpixel((0, 0)) == blue
    assert clip.frame(-1 / 30).getpixel((0, 0)) == blue
    assert clip.frame(31).getpixel((0, 0)) == red
    with closing(clip.reader()) as reader:
        for t, color in [(0, red), (30, blue), (30, blue), (31, red), (61, blue), (2, red), (-1 / 30, blue)]:
            assert reader.frame(t).getpixel((0, 0)) == color


@ffmpeg
def test_independent_reads_explicit_limit_and_list_api(tmp_path):
    file = make_clip(tmp_path / "short.mkv")
    clip = VideoSource(file, max_frames=3)
    assert clip.is_motion
    assert [f.getpixel((0, 0)) for f in clip.frames] == [red, red, blue]
    assert not VideoSource(file, max_frames=1).is_motion
    with closing(clip.reader()) as first, closing(clip.reader()) as second:
        picture = first.frame(2 / 30)
        picture.putpixel((0, 0), red)
        assert second.frame(0).getpixel((0, 0)) == red
        assert first.frame(2 / 30).getpixel((0, 0)) == blue
        assert first.frame(3 / 30).getpixel((0, 0)) == red
        assert second.frame(5 / 30).getpixel((0, 0)) == blue


@ffmpeg
def test_video_panel_loop_matches_independent_stills(tmp_path):
    clip = VideoSource(make_clip(tmp_path / "clip.mkv"))
    spec = SplitSpec(inputs=[clip, clip], duration=0.3, width=320, fps=30, show_labels=False, animate=False)
    values = [frame.getpixel((80, 90)) for frame in exporter.iter_frames(spec)]
    assert values == [red, red, blue, blue] * 2 + [red]


def fake_video(script):
    # Supply a deterministic subprocess, including failure modes hard to
    # produce with an actual container. The normal reader still owns its pipes.
    video = object.__new__(VideoSource)
    video.path = "test.mkv"
    video.fps = 30
    video.size = (1, 1)
    video._command = [sys.executable, "-c", "import sys,time; " + script]
    return video


@pytest.mark.parametrize(
    ("script", "error"),
    [
        ("sys.stdout.buffer.write(b'xyzxy')", "Incomplete RGB"),
        (
            "sys.stdout.buffer.write(b'xyz'); sys.stderr.write('x'*1048576 + 'broken input'); sys.exit(9)",
            "broken input",
        ),
        ("sys.exit(0)", "Missing video frames"),
    ],
)
def test_failed_decoder_never_wraps_or_replaces_gif(tmp_path, monkeypatch, script, error):
    final = tmp_path / "old.gif"
    final.write_bytes(b"approved")
    monkeypatch.setattr(exporter, "_ffmpeg", lambda: sys.executable)
    video = fake_video(script)
    spec = SplitSpec(inputs=[video, video], width=320, fps=30, duration=0.25)
    with pytest.raises(ValueError, match=error) as message:
        export(spec, final)
    assert len(str(message.value)) < 2400
    assert final.read_bytes() == b"approved"
    assert list(tmp_path.iterdir()) == [final]


def test_cancelling_render_reaps_both_readers(monkeypatch):
    processes = []
    popen = subprocess.Popen

    def record(*args, **kwargs):
        child = popen(*args, **kwargs)
        processes.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", record)
    clip = fake_video("sys.stdout.buffer.write(b'xyz'); sys.stdout.flush(); time.sleep(30)")
    spec = SplitSpec(inputs=[clip, clip], width=320)
    with closing(exporter.iter_frames(spec)) as frames:
        next(frames)
        assert len(processes) == 2
    assert all(child.poll() is not None and child.stdout.closed for child in processes)


def test_replacing_same_photo_name_refreshes_next_render(tmp_path):
    name = tmp_path / "photo.png"
    for color in (red, blue):
        Image.new("RGB", (32, 18), color).save(name)
        assert load_source(name).frame(0).getpixel((0, 0)) == color


@pytest.mark.parametrize("method", [export, exporter.write_mp4, exporter.write_gif])
@pytest.mark.parametrize("alias", ["same", "hard", "parent"])
@pytest.mark.parametrize("missing", [False, True])
def test_output_cannot_replace_other_panel(tmp_path, method, alias, missing):
    file = tmp_path / "photo.png"
    Image.new("RGB", (32, 18), red).save(file)
    data = file.read_bytes()
    target = file
    if alias == "hard":
        target = tmp_path / "alias.png"
        target.hardlink_to(file)
    if alias == "parent":
        directory = tmp_path / "link"
        directory.symlink_to(tmp_path, target_is_directory=True)
        target = directory / file.name
    spec = SplitSpec(inputs=[Image.new("RGB", (4, 4)), file], width=320)
    out = target.parent / "new" / ".." / target.name if missing else target
    with pytest.raises(ValueError, match="panel input"):
        method(spec, out)
    assert not (tmp_path / "new").exists()
    assert target.read_bytes() == file.read_bytes() == data


def test_cli_accepts_the_real_parent_of_a_directory_link(tmp_path):
    source = tmp_path / "photo.png"
    Image.new("RGB", (8, 8), blue).save(source)
    before = source.read_bytes()
    args = ["render", "-i", str(source), "-i", str(source), "--width", "128", "--no-labels", "-o"]
    assert cli.main([*args, str(tmp_path / "new" / ".." / source.name)]) == 2
    assert not (tmp_path / "new").exists()
    folder = tmp_path / "renders" / "sub"
    folder.mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(folder, target_is_directory=True)
    assert cli.main([*args, str(link / ".." / "new" / ".." / source.name)]) == 0
    with Image.open(folder.parent / source.name) as result:
        assert result.size == (128, 72)
    assert source.read_bytes() == before


def test_recheck_panel_alias_before_replacement(tmp_path, monkeypatch):
    source = tmp_path / "photo.png"
    Image.new("RGB", (8, 8), red).save(source)
    out = tmp_path / "output.png"

    def render(*args, **kwargs):
        out.hardlink_to(source)
        return Image.new("RGB", (4, 4), blue)

    monkeypatch.setattr(exporter, "render_frame", render)
    with pytest.raises(ValueError, match="panel input"):
        export(SplitSpec(inputs=[load_source(source)]), out)
    assert source.samefile(out)
    assert not list(tmp_path.glob(".splitframe-*"))


@ffmpeg
def test_video_object_and_cli_protect_source(tmp_path):
    path = make_clip(tmp_path / "clip.mkv")
    dest = tmp_path / "out.mp4"
    dest.hardlink_to(path)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="panel input"):
        export(SplitSpec(inputs=[VideoSource(path)]), dest)
    assert cli.main(["render", "-i", str(path), "-o", str(dest)]) == 2
    assert path.read_bytes() == dest.read_bytes() == original


def test_sheet_and_gif_fail_together_during_encoding(tmp_path, monkeypatch):
    sheet = tmp_path / "sheet.png"
    demo = tmp_path / "demo.gif"
    palette = demo.with_suffix(".palette.png")
    originals = {sheet: b"sheet", demo: b"gif", palette: b"keep"}
    for path, data in originals.items():
        path.write_bytes(data)

    def fail(command):
        Path(command[-1]).write_bytes(b"partial")
        if command[-1].endswith(".gif"):
            raise RuntimeError("failed encoding")

    pixel = Image.new("RGB", (8, 8))
    monkeypatch.setattr(cli, "render_proof_sheet", lambda **kwargs: pixel)
    monkeypatch.setattr(showcase, "_demo_frames", lambda *args: iter([pixel]))
    monkeypatch.setattr(showcase, "_ffmpeg", lambda: sys.executable)
    monkeypatch.setattr(showcase, "_run", fail)
    assert cli.main(["sheet", "-o", str(sheet), "--gif", str(demo)]) == 2
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == originals


@pytest.mark.parametrize("missing", [False, True])
def test_sheet_rejects_aliased_gif_before_rendering(tmp_path, monkeypatch, missing):
    sheet = tmp_path / "sheet.png"
    sheet.write_bytes(b"keep")
    alias = tmp_path / "other.gif"
    alias.hardlink_to(sheet)
    monkeypatch.setattr(cli, "render_proof_sheet", lambda **kwargs: pytest.fail("render started"))
    target = tmp_path / "new" / ".." / alias.name if missing else alias
    assert cli.main(["sheet", "-o", str(sheet), "--gif", str(target)]) == 2
    assert not (tmp_path / "new").exists()
    assert sheet.samefile(alias) and sheet.read_bytes() == b"keep"


@ffmpeg
def test_demo_palette_is_private_and_loop_ends_on_time(tmp_path, monkeypatch):
    demo = tmp_path / "approved.gif"
    palette = demo.with_suffix(".palette.png")
    palette.write_bytes(b"unrelated")
    colors = [red, blue] * 12
    monkeypatch.setattr(
        showcase, "_demo_frames", lambda *args: (Image.new("RGB", (16, 16), c) for c in colors)
    )
    assert showcase.render_demo_gif(demo, fps=24) == demo
    assert palette.read_bytes() == b"unrelated"
    with Image.open(demo) as image:
        assert image.n_frames == len(colors)
        delay = 0
        for i, color in enumerate(colors):
            image.seek(i)
            assert image.convert("RGB").getpixel((0, 0)) == color
            delay += image.info["duration"]
        assert delay == 1000
    assert set(tmp_path.iterdir()) == {demo, palette}


@pytest.mark.parametrize("kind", ["opened", "loaded", "loaded-open", "source"])
def test_loaded_image_retains_its_filename(tmp_path, kind):
    from splitframe.sources import ImageSource

    file = tmp_path / "photo.png"
    Image.new("RGB", (32, 18), "gold").save(file)
    previous = file.read_bytes()
    with Image.open(file) as im:
        value = {
            "opened": im,
            "loaded": load_source(file),
            "loaded-open": load_source(im),
            "source": ImageSource(im),
        }[kind]
        with pytest.raises(ValueError, match="panel input"):
            export(SplitSpec(inputs=[value, value], width=320), file)
    assert file.read_bytes() == previous


@ffmpeg
@pytest.mark.parametrize(("fps", "count", "expected"), [(8, 2, 250), (24, 4, 170), (30, 2, 70)])
def test_gif_duration_uses_a_rounded_final_timestamp(tmp_path, monkeypatch, fps, count, expected):
    spec = SplitSpec(fps=fps, duration=count / fps, width=320)
    monkeypatch.setattr(exporter, "prepare_sources", lambda spec: [])

    def solid(spec, t, sources):
        return Image.new("RGB", spec.size, (round(t * fps) * 60, 100, 200))

    monkeypatch.setattr(exporter, "render_frame", solid)
    output = exporter.write_gif(spec, tmp_path / "cut.gif", gif_fps=fps)
    with Image.open(output) as clip:
        assert clip.n_frames == count
        duration = 0
        for i in range(count):
            clip.seek(i)
            duration += clip.info["duration"]
        assert duration == expected


def test_artwork_is_reused_only_within_its_composition(monkeypatch):
    from splitframe import renderer

    label = renderer._badge
    drawn = []

    def record(text, *args):
        drawn.append(text)
        return label(text, *args)

    monkeypatch.setattr(renderer, "_badge", record)
    values = [Image.new("RGB", (320, 180), color) for color in (red, blue)]
    spec = SplitSpec(layout="pip-editorial", width=320, inputs=values, labels=["A", "B"])
    panels = renderer.prepare_sources(spec)
    first = renderer.render_frame(spec, 3.0, sources=panels)
    for time in (3.0, 3.5, 3.2):
        renderer.render_frame(spec, time, sources=panels)
    assert sorted(drawn) == ["A", "B"]
    changed = spec.copy(labels=["A", "C"])
    renderer.render_frame(changed, 3.0, sources=panels)
    assert drawn[-1] == "C"
    second = renderer.render_frame(spec, 3.0, sources=renderer.prepare_sources(spec))
    assert len(drawn) == 5
    assert first.tobytes() == second.tobytes()
