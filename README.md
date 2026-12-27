# splitframe

**Documentary multi-panel split-screen, before/after wipe & picture-in-picture compositor**: six broadcast layouts, animated reveals, Ken Burns panel motion, built-in procedural documentary plates, PNG / GIF / MP4 export, and a local dark-mode Web UI (`splitframe studio`). Pure CPU Python (NumPy + Pillow + ffmpeg).

![splitframe animated demo: before/after wipe and multi-panel reveals](docs/demo.gif)

---

## Six Broadcast Layouts

![splitframe proof sheet showing all six layouts](docs/proof-sheet.png)

| # | Layout | What it does | Default panels |
| --- | --- | --- | --- |
| 01 | `side-by-side` | 50/50 or custom-ratio dual comparison with a crisp divider rule and corner labels (stacks vertically in 9:16) | 2 |
| 02 | `before-after-wipe` | Sweeping divider handle comparing Before vs After, glowing hairline and era badges | 2 |
| 03 | `diagonal-split` | Angled dual-panel split with an animated slide-in | 2 |
| 04 | `triptych` | Three-column documentary narrative with a staggered reveal | 3 |
| 05 | `quad-grid` | 2×2 multi-angle / timeline grid with synchronized timecode tags and panel labels | 4 |
| 06 | `pip-editorial` | Main canvas plus a framed picture-in-picture inset with drop shadow, rounded border and callout label | 2 |

---

## Features

- **Inputs**: still images (PNG/JPEG/WebP/TIFF), video clips (MP4/MOV/WebM/GIF, decoded with ffmpeg), or eight built-in procedural documentary plates (`harbour-1962`, `harbour-2026`, `ridge-dawn`, `dunes-dusk`, `coast-aerial`, `forest-mist`, `city-night`, `archive-map`). The CLI, tests, proof sheet and studio all run with zero external assets.
- **Compositing controls**: border/gutter width and color, divider and accent colors, panel labels, split ratio, diagonal angle, fixed or animated wipe position, PiP corner.
- **Aspect ratios**: `16:9`, `9:16` (Shorts/Reels), `1:1`, plus `4:5`, `4:3`, `21:9`.
- **Animation**: configurable easing curves (`linear`, `ease-in-cubic`, `ease-out-cubic`, `ease-in-out-cubic`, `ease-in-out-sine`, `ease-out-expo`, `ease-out-back`), staggered panel reveals, label slides, and subtle per-panel Ken Burns pan/zoom.
- **Output**: PNG stills (hero frame or any timestamp), animated GIF, H.264 MP4.

---

## Quickstart

```bash
pip install splitframe          # or: pip install -e .  from a clone
# ffmpeg must be on PATH for GIF/MP4 export and video inputs

# Built-in demo plates, no assets required
splitframe render --layout before-after-wipe -o wipe.mp4 --duration 5
splitframe render --layout quad-grid -o quad.png

# Your own footage
splitframe render -l side-by-side -i before.jpg -i after.mp4 --labels "THEN · 1962|NOW · 2026" -o compare.mp4
splitframe render -l pip-editorial -i aerial.mp4 -i chart.png --aspect 9:16 -o short.mp4

# Proof sheet and demo GIF
splitframe sheet -o docs/proof-sheet.png
splitframe demo -o docs/demo.gif
```

---

## CLI Reference

```text
splitframe render   Render a layout to PNG, GIF or MP4
splitframe sheet    Render the 6-layout comparison proof sheet
splitframe demo     Render the animated demo GIF showcase
splitframe studio   Launch the local dark-mode Web UI
splitframe layouts  List layout presets and built-in plates
```

`splitframe render` options:

| Option | Default | Description |
| --- | --- | --- |
| `-l, --layout` | `side-by-side` | One of the six layout presets |
| `-i, --input` | demo plates | Panel input (repeat per panel): image, video or plate name |
| `-o, --output` | `splitframe-<layout>.png` | Output path; format from extension (`.png`, `.gif`, `.mp4`) |
| `--labels` | layout defaults | Panel labels, repeatable or `\|`-separated |
| `--no-labels` | off | Hide labels and badges |
| `--aspect` | `16:9` | `16:9`, `9:16`, `1:1`, `4:5`, `4:3`, `21:9` |
| `--width`, `--height` | 1080 short side | Output size in pixels |
| `--duration`, `--fps` | `5.0`, `30` | Animation length and frame rate |
| `--time` | hero frame | Timestamp (s) for PNG stills |
| `--ratio` | `0.5` | Split ratio for side-by-side / diagonal (0.15–0.85) |
| `--divider-position` | animated | Fixed before/after divider position (0.05–0.95) |
| `--angle` | `14` | Diagonal split angle in degrees |
| `--border-width`, `--border-color` | auto, `#0b0d12` | Gutter width and color |
| `--divider-color`, `--accent` | `#f4efe4`, `#f2b544` | Hairline and accent colors |
| `--easing` | `ease-in-out-cubic` | Animation easing curve |
| `--ken-burns` | `0.06` | Ken Burns zoom amount per panel (`0` disables) |
| `--no-animate` | off | Disable intro animation |
| `--pip-position` | `bottom-right` | PiP inset corner |
| `--gif-fps` | `min(fps, 15)` | GIF frame rate |

---

## Python API

```python
from splitframe import SplitSpec, export, render_frame

spec = SplitSpec(
    layout="before-after-wipe",
    inputs=["before.jpg", "after.jpg"],   # omit for built-in demo plates
    labels=["BEFORE · 1962", "AFTER · 2026"],
    aspect="16:9",
    duration=5.0,
    fps=30,
    easing="ease-in-out-cubic",
    ken_burns=0.06,
)

hero = render_frame(spec, still=True)      # settled still (PIL Image)
mid = render_frame(spec, t=1.8)            # any timestamp

export(spec, "wipe.png")
export(spec, "wipe.gif")
export(spec, "wipe.mp4")
```

---

## splitframe studio

```bash
splitframe studio --port 8765
```

Opens a local dark-mode Web UI (stdlib `http.server`, no external services) with:

- a layout picker for all six layouts,
- aspect buttons (16:9, 9:16, 1:1, 4:5),
- split ratio, divider position, diagonal angle, PiP corner, border width/color, accent color and Ken Burns sliders,
- editable panel labels and per-panel plate selection,
- a live preview with a timeline scrubber and play button,
- one-click **PNG** download and **GIF** export.

---

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

## License

MIT © proofgauge

## Replacing an existing export

For split-screen PNG, GIF and video output, choose a regular file in a writable directory with enough room for a new copy. The exporter prepares the replacement beside the destination. It only replaces the previous file after a successful write and a nonempty result. Symlinks and directory destinations are rejected for these file outputs. A nonempty file can still contain invalid media.

Palette files stay inside a temporary directory so an existing .palette.png next to the requested GIF is left alone.

Covered entry points include `write_mp4`, `write_gif`, `export`. Run `python -m pytest -q tests/test_output_commit.py` to exercise interrupted and successful writes.

## Interrupted exports

MP4 writers check frame dimensions and counts before publishing the output. A rendering exception or keyboard interrupt stops the encoder and leaves any existing export in place. Diagnostics go to a temporary file while frames are sent, so a full error pipe cannot block the render. Only the final 2 KiB are included in encoder errors. Allow space on the temporary volume for logs.

GIF export stores sampled RGB frames on disk for the palette pass. Free space needed beside the output is about `width × height × 3 × sampled frames` bytes in addition to the GIF. Set `max_width` or `gif_fps` to reduce this. Both must be positive when supplied.

### Encoder time limit

The streaming FFmpeg writer allows 300 seconds for each frame write and
another 300 seconds for the final flush and encoder exit. Rendering time
between writes does not consume this allowance. If the encoder stops reading
or fails to exit in time, the writer stops it and preserves the previous
output. The error identifies the frame or finalization step.

Set `SPLITFRAME_ENCODER_TIMEOUT` to a positive number of seconds up to 86400
before starting the process to change this limit. Slow storage and long
finalization steps may need a larger allowance. This setting applies to
the streaming writer only.

### Small screens

The Studio adapts its controls and preview to narrow windows. Resizing the page leaves the export dimensions unchanged.

To check the layout locally, start `splitframe studio` on the loopback address.
With Node.js, Playwright and Chromium installed, run the command below in a
second terminal. Set `STUDIO_URL` to the local URL printed by Studio.
The test checks the actual page at eight widths from 320 to 1280 pixels.
Playwright is only needed for this test.

```sh
node tests/check-studio.cjs "$STUDIO_URL"
```

### Video panels and repeated exports

A panel plays through the input at the composition frame rate and repeats
at the end of the sampled clip. The old default repeated frame zero after
900 frames (30 seconds at 30 fps). To deliberately repeat a shorter excerpt
from Python, pass `VideoSource(path, fps=30, max_frames=900)` as a panel.
The existing `max_side` argument limits the decoded **width** to 1920 pixels
by default and preserves the aspect ratio.

MP4, GIF and `iter_frames` use a sequential decoder per active panel. Close
the iterator if you break early. A single still may decode from the start
to the requested time, and jumping backwards restarts decoding. Keep the
video files available throughout the render. Explicitly accessing
`VideoSource.frames` loads the entire sampled sequence into memory.

In a Linux test with two six-second 640×360 inputs at 24 fps, the Python
process peaked at about 42 MiB while rendering 72 frames, down from 385 MiB.
FFmpeg child processes use additional memory. All 72 RGB frames and the
decoded MP4, GIF and still image matched the earlier version on these inputs.

Keep each output separate from every input, including hard links.
This check covers paths, opened images with a filename and images returned
by `load_source`. For example, `new/../photo.png` cannot replace the input
`photo.png` even if `new` is missing. The exporter follows directory symlinks
and checks again before replacement. A Pillow edit can strip a filename.
Retain original paths when handling edited images.

GIF frame delays use whole centiseconds and
round a positive half tick up. Two frames at 8 fps play for 250 ms. A new
export reopens photos even when a file was replaced under the same name.
The demo GIF now uses temporary disk space for its RGB frames and palette,
leaving any existing `*.palette.png` beside the destination alone. Use a
`.png` for the proof sheet and a separate `.gif` for its optional animation.
Both are rendered before the sheet is replaced. Final file renames are
separate, so interruption between renames can leave a mixed pair.

Run `python -m pytest tests/test_video_delivery.py` with FFmpeg on the path
to check looping, cancellation, input collisions and GIF timing.
