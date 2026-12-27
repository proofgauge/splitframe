"""Command-line interface for splitframe."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from splitframe import __version__
from splitframe._output import check_destination, staged_output
from splitframe.exporter import export
from splitframe.models import ASPECTS, EASINGS, LAYOUTS, SplitSpec
from splitframe.plates import plate_names
from splitframe.showcase import render_demo_gif, render_proof_sheet


def _split_labels(values: list[str] | None) -> list[str] | None:
    if not values:
        return None
    out: list[str] = []
    for v in values:
        out.extend(part.strip() for part in v.split("|"))
    return out


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="splitframe",
        description="Documentary multi-panel split-screen, before/after wipe & picture-in-picture compositor.",
    )
    parser.add_argument("--version", action="version", version=f"splitframe {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("render", help="Render a layout to PNG, GIF or MP4.")
    p.add_argument("-l", "--layout", choices=LAYOUTS, default="side-by-side", help="Layout preset.")
    p.add_argument("-i", "--input", action="append", default=[],
                   help="Panel input: image, video clip or built-in plate name (repeat per panel). "
                        "Omit to use the built-in documentary demo plates.")
    p.add_argument("-o", "--output", default=None, help="Output path (.png, .gif or .mp4).")
    p.add_argument("--labels", action="append", default=None,
                   help="Panel labels, repeatable or '|'-separated. Use '' to hide a label.")
    p.add_argument("--no-labels", action="store_true", help="Hide all labels and badges.")
    p.add_argument("--aspect", choices=list(ASPECTS), default="16:9", help="Aspect ratio preset.")
    p.add_argument("--width", type=int, default=None, help="Output width in pixels.")
    p.add_argument("--height", type=int, default=None, help="Output height in pixels.")
    p.add_argument("--duration", type=float, default=5.0, help="Animation duration in seconds.")
    p.add_argument("--fps", type=int, default=30, help="Frames per second for GIF/MP4.")
    p.add_argument("--time", type=float, default=None, help="Timestamp (s) for PNG stills; default is the hero frame.")
    p.add_argument("--ratio", type=float, default=0.5, help="Split ratio for side-by-side / diagonal (0.15-0.85).")
    p.add_argument("--divider-position", type=float, default=None,
                   help="Fixed before/after divider position (0.05-0.95); default animates the sweep.")
    p.add_argument("--angle", type=float, default=14.0, help="Diagonal split angle in degrees (-35..35).")
    p.add_argument("--border-width", type=float, default=None, help="Gutter/border width in pixels.")
    p.add_argument("--border-color", default="#0b0d12", help="Gutter/border color.")
    p.add_argument("--divider-color", default="#f4efe4", help="Divider hairline color.")
    p.add_argument("--accent", default="#f2b544", help="Accent color for label bars and handles.")
    p.add_argument("--easing", choices=list(EASINGS), default="ease-in-out-cubic", help="Animation easing curve.")
    p.add_argument("--ken-burns", type=float, default=0.06, help="Ken Burns zoom amount per panel (0 disables).")
    p.add_argument("--no-animate", action="store_true", help="Disable intro animation (Ken Burns still applies).")
    p.add_argument("--pip-position", default="bottom-right",
                   choices=["bottom-right", "bottom-left", "top-right", "top-left"], help="PiP inset corner.")
    p.add_argument("--gif-fps", type=int, default=None, help="GIF frame rate (default min(fps, 15)).")

    p_sheet = sub.add_parser("sheet", help="Render the 6-layout comparison proof sheet.")
    p_sheet.add_argument("-o", "--output", default="docs/proof-sheet.png", help="Output PNG path.")
    p_sheet.add_argument("--width", type=int, default=1920, help="Sheet width in pixels.")
    p_sheet.add_argument("--gif", default=None, help="Also render the animated demo GIF to this path.")

    p_demo = sub.add_parser("demo", help="Render the animated demo GIF showcase.")
    p_demo.add_argument("-o", "--output", default="docs/demo.gif", help="Output GIF path.")
    p_demo.add_argument("--width", type=int, default=640, help="GIF width in pixels.")
    p_demo.add_argument("--fps", type=int, default=10, help="GIF frame rate.")

    p_studio = sub.add_parser("studio", help="Launch the local dark-mode Web UI.")
    p_studio.add_argument("--host", default="127.0.0.1", help="Bind host.")
    p_studio.add_argument("--port", type=int, default=8765, help="Bind port.")
    p_studio.add_argument("--no-browser", action="store_true", help="Do not open a browser.")

    sub.add_parser("layouts", help="List layout presets and built-in plates.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "render":
            ext = Path(args.output).suffix.lower() if args.output else ".png"
            output = args.output or f"splitframe-{args.layout}{ext}"
            spec = SplitSpec(
                layout=args.layout,
                inputs=list(args.input),
                labels=_split_labels(args.labels),
                aspect=args.aspect,
                width=args.width,
                height=args.height,
                duration=args.duration,
                fps=args.fps,
                ratio=args.ratio,
                border_width=args.border_width,
                border_color=args.border_color,
                divider_color=args.divider_color,
                accent_color=args.accent,
                easing=args.easing,
                ken_burns=args.ken_burns,
                animate=not args.no_animate,
                show_labels=not args.no_labels,
                divider_position=args.divider_position,
                angle=args.angle,
                pip_position=args.pip_position,
            )
            out = export(spec, output, time_s=args.time, gif_fps=args.gif_fps)
            w, h = spec.size
            print(f"splitframe: wrote {out} ({spec.layout}, {w}x{h})")
            return 0
        if args.command == "sheet":
            out = Path(args.output)
            gif = Path(args.gif) if args.gif else None
            if gif:
                sheet_path, gif_path = check_destination(out), check_destination(gif)
                if sheet_path == gif_path or (
                    sheet_path.is_file() and gif_path.is_file() and gif_path.samefile(sheet_path)
                ):
                    raise ValueError("Choose separate files for the sheet and GIF")
            if out.suffix.lower() != ".png":
                raise ValueError("Choose a .png file for the proof sheet")
            with staged_output(out) as staged:
                render_proof_sheet(width=args.width).save(staged, optimize=True)
                if gif:
                    render_demo_gif(gif)
            print(f"splitframe: wrote {out}")
            if gif:
                print(f"splitframe: wrote {args.gif}")
            return 0
        if args.command == "demo":
            render_demo_gif(args.output, width=args.width, fps=args.fps)
            print(f"splitframe: wrote {args.output}")
            return 0
        if args.command == "studio":
            from splitframe.studio import launch_studio

            launch_studio(host=args.host, port=args.port, open_browser=not args.no_browser)
            return 0
        if args.command == "layouts":
            print("Layouts:")
            for name in LAYOUTS:
                print(f"  {name}")
            print("Built-in plates:")
            for name in plate_names():
                print(f"  {name}")
            return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"splitframe: error: {exc}", file=sys.stderr)
        return 2
    parser.error("unknown command")
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
