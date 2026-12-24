"""Layout, rendering and spec tests."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from splitframe import LAYOUTS, SplitSpec, __version__, render_frame, render_plate
from splitframe.models import ASPECTS, EASINGS, PANEL_COUNT, get_easing, parse_color, resolve_size
from splitframe.plates import PLATES, plate_names
from splitframe.renderer import wipe_position


def _arr(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.int16)


def test_version():
    assert __version__ == "1.0.0"


def test_six_layouts():
    assert len(LAYOUTS) == 6
    assert set(LAYOUTS) == {
        "side-by-side", "before-after-wipe", "diagonal-split", "triptych", "quad-grid", "pip-editorial"
    }


@pytest.mark.parametrize("layout", LAYOUTS)
def test_each_layout_renders_demo(layout):
    img = render_frame(SplitSpec(layout=layout, width=480), still=True)
    assert img.size == (480, 270)
    assert img.mode == "RGB"
    a = _arr(img)
    assert a.std() > 10  # not a flat frame


@pytest.mark.parametrize("aspect,expected", [("16:9", (640, 360)), ("9:16", (360, 640)), ("1:1", (640, 640))])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_aspect_ratios(layout, aspect, expected):
    w = expected[0] if aspect != "9:16" else None
    h = 640 if aspect == "9:16" else None
    img = render_frame(SplitSpec(layout=layout, aspect=aspect, width=w, height=h), still=True)
    assert img.size == expected


def test_resolve_size_defaults_and_errors():
    assert resolve_size("16:9") == (1920, 1080)
    assert resolve_size("9:16") == (1080, 1920)
    assert resolve_size("1:1") == (1080, 1080)
    assert resolve_size("4:3", width=801) == (800, 600)
    with pytest.raises(ValueError):
        resolve_size("3:2")
    with pytest.raises(ValueError):
        resolve_size("16:9", width=20)
    assert set(ASPECTS) >= {"16:9", "9:16", "1:1"}


def test_invalid_specs():
    with pytest.raises(ValueError):
        SplitSpec(layout="nope")
    with pytest.raises(ValueError):
        SplitSpec(ratio=0.95)
    with pytest.raises(ValueError):
        SplitSpec(easing="bouncy")
    with pytest.raises(ValueError):
        SplitSpec(duration=0)
    with pytest.raises(ValueError):
        SplitSpec(pip_position="middle")
    with pytest.raises(ValueError):
        SplitSpec(aspect="5:7")


def test_labels_resolution():
    s = SplitSpec(layout="triptych", labels=["A"])
    assert s.resolved_labels()[0] == "A"
    assert len(s.resolved_labels()) == 3
    assert SplitSpec(layout="quad-grid").panel_count == 4
    assert PANEL_COUNT["pip-editorial"] == 2


def test_custom_labels_change_pixels():
    a = render_frame(SplitSpec(layout="side-by-side", width=480), still=True)
    b = render_frame(SplitSpec(layout="side-by-side", width=480, labels=["ALPHA", "OMEGA"]), still=True)
    assert np.abs(_arr(a) - _arr(b)).sum() > 0


def test_no_labels_changes_pixels():
    a = render_frame(SplitSpec(layout="quad-grid", width=480), still=True)
    b = render_frame(SplitSpec(layout="quad-grid", width=480, show_labels=False), still=True)
    assert np.abs(_arr(a) - _arr(b)).sum() > 0


def test_ratio_moves_divider():
    a = _arr(render_frame(SplitSpec(layout="side-by-side", width=480, ratio=0.3), still=True))
    b = _arr(render_frame(SplitSpec(layout="side-by-side", width=480, ratio=0.7), still=True))
    # the gutter column differs between the two ratios
    col_a = np.abs(np.diff(a.mean(axis=(0, 2))))
    col_b = np.abs(np.diff(b.mean(axis=(0, 2))))
    assert abs(int(np.argmax(col_a)) - int(np.argmax(col_b))) > 100


def test_border_color_and_width():
    img = render_frame(SplitSpec(layout="quad-grid", width=480, border_width=20, border_color="#ff0000"), still=True)
    a = _arr(img)
    # centre of the vertical gutter should be red-ish or accent dot; sample near top
    px = a[5, 240]
    assert px[0] > 200 and px[1] < 60 and px[2] < 60


def test_zero_border_has_no_gutter():
    img = render_frame(SplitSpec(layout="side-by-side", width=480, border_width=0), still=True)
    assert img.size == (480, 270)


def test_divider_position_fixed():
    s = SplitSpec(layout="before-after-wipe", divider_position=0.25)
    assert wipe_position(s, 0.0) == 0.25
    assert wipe_position(s, 3.0) == 0.25


def test_wipe_sweeps_over_time():
    s = SplitSpec(layout="before-after-wipe", duration=5.0)
    positions = [wipe_position(s, t) for t in np.linspace(0, 5, 30)]
    assert max(positions) - min(positions) > 0.4
    assert all(0.05 <= p <= 0.95 for p in positions)


def test_wipe_frames_differ_between_times():
    s = SplitSpec(layout="before-after-wipe", width=480, duration=4)
    a = render_frame(s, t=0.3)
    b = render_frame(s, t=1.6)
    assert np.abs(_arr(a) - _arr(b)).mean() > 2


@pytest.mark.parametrize("layout", LAYOUTS)
def test_animation_intro_differs_from_settled(layout):
    s = SplitSpec(layout=layout, width=480, duration=4)
    start = render_frame(s, t=0.0)
    settled = render_frame(s, t=3.9)
    assert np.abs(_arr(start) - _arr(settled)).mean() > 1


def test_ken_burns_changes_over_time():
    s = SplitSpec(layout="pip-editorial", width=480, duration=4, ken_burns=0.15)
    a = render_frame(s, t=2.5)
    b = render_frame(s, t=4.0)
    assert np.abs(_arr(a) - _arr(b)).mean() > 0.2
    s0 = s.copy(ken_burns=0.0)
    c = render_frame(s0, t=2.5)
    d = render_frame(s0, t=4.0)
    assert np.abs(_arr(c) - _arr(d)).mean() < np.abs(_arr(a) - _arr(b)).mean()


@pytest.mark.parametrize("name", list(EASINGS))
def test_easings_bounds(name):
    f = get_easing(name)
    assert f(0.0) == pytest.approx(0.0, abs=1e-9)
    assert f(1.0) == pytest.approx(1.0, abs=1e-9)
    assert f(-1) == pytest.approx(0.0)
    assert f(2) == pytest.approx(1.0)


def test_unknown_easing():
    with pytest.raises(ValueError):
        get_easing("zigzag")


def test_parse_color():
    assert parse_color("#fff") == (255, 255, 255)
    assert parse_color("0b0d12") == (11, 13, 18)
    assert parse_color((1, 2, 3)) == (1, 2, 3)
    with pytest.raises(ValueError):
        parse_color("#12")
    with pytest.raises(ValueError):
        parse_color("#zzzzzz")


def test_plates_deterministic_and_listed():
    names = plate_names()
    assert len(names) == len(PLATES) >= 8
    a = render_plate("ridge-dawn", 320, 180)
    b = render_plate("ridge-dawn", 320, 180)
    assert np.array_equal(_arr(a), _arr(b))
    assert a.size == (320, 180)
    with pytest.raises(ValueError):
        render_plate("missing-plate")


def test_pip_positions():
    br = _arr(render_frame(SplitSpec(layout="pip-editorial", width=480), still=True))
    tl = _arr(render_frame(SplitSpec(layout="pip-editorial", width=480, pip_position="top-left"), still=True))
    assert np.abs(br - tl).mean() > 3


def test_diagonal_angle():
    a = _arr(render_frame(SplitSpec(layout="diagonal-split", width=480, angle=0), still=True))
    b = _arr(render_frame(SplitSpec(layout="diagonal-split", width=480, angle=25), still=True))
    assert np.abs(a - b).mean() > 2
