"""Local dark-mode Web UI for splitframe (splitframe studio)."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import webbrowser
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from splitframe.exporter import export
from splitframe.models import DEFAULT_LABELS, LAYOUT_INFO, LAYOUTS, SplitSpec
from splitframe.plates import plate_names
from splitframe.renderer import render_frame

PREVIEW_LONG_SIDE = 960


def studio_html() -> str:
    return resources.files("splitframe").joinpath("studio.html").read_text(encoding="utf-8")


def _f(q: dict[str, list[str]], key: str, default: float | None) -> float | None:
    if key not in q or q[key][0] == "":
        return default
    try:
        return float(q[key][0])
    except ValueError:
        return default


def spec_from_query(query: str, preview: bool = True) -> tuple[SplitSpec, float | None]:
    """Build a SplitSpec from studio query parameters."""
    q = parse_qs(query, keep_blank_values=True)
    layout = q.get("layout", ["side-by-side"])[0]
    if layout not in LAYOUTS:
        layout = "side-by-side"
    aspect = q.get("aspect", ["16:9"])[0]
    labels = None
    if "labels" in q:
        labels = q["labels"][0].split("|")
    inputs: list[str] = []
    n = int(LAYOUT_INFO.get(layout, {"panels": "2"})["panels"])
    for i in range(n):
        v = q.get(f"in{i}", [""])[0]
        if v and v in plate_names():
            inputs.append(v)
    if inputs and len(inputs) < n:
        inputs = []
    spec = SplitSpec(
        layout=layout,
        inputs=inputs,
        labels=labels,
        aspect=aspect or "16:9",
        ratio=float(_f(q, "ratio", 0.5) or 0.5),
        border_width=_f(q, "border_width", None),
        border_color=q.get("border_color", ["#0b0d12"])[0],
        accent_color=q.get("accent", ["#f2b544"])[0],
        ken_burns=float(_f(q, "ken_burns", 0.06) or 0.0),
        show_labels=q.get("show_labels", ["1"])[0] != "0",
        divider_position=_f(q, "divider", None),
        angle=float(_f(q, "angle", 14.0) or 0.0),
        pip_position=q.get("pip", ["bottom-right"])[0],
        duration=5.0,
        fps=15,
    )
    if preview and "full" not in q:
        aw, ah = spec.size
        w = _f(q, "w", PREVIEW_LONG_SIDE) or PREVIEW_LONG_SIDE
        if aw >= ah:
            spec.width = int(w)
            spec.height = None
        else:
            spec.height = int(w * 16 / 9) if aspect == "9:16" else int(w)
            spec.width = None
    t = _f(q, "t", None)
    return spec, t


@lru_cache(maxsize=64)
def _preview_png(query: str) -> bytes:
    spec, t = spec_from_query(query)
    frame = render_frame(spec, still=True) if t is None else render_frame(spec, t=t)
    buf = io.BytesIO()
    frame.save(buf, format="PNG")
    return buf.getvalue()


class StudioHandler(BaseHTTPRequestHandler):
    server_version = "splitframe-studio/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send(self, body: bytes, ctype: str, status: int = 200, download: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        path = url.path
        try:
            if path in {"/", "/index.html"}:
                self._send(studio_html().encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/meta":
                layouts = {
                    k: {**LAYOUT_INFO[k], "labels": DEFAULT_LABELS[k]} for k in LAYOUTS
                }
                body = json.dumps({"layouts": layouts, "plates": plate_names()}).encode()
                self._send(body, "application/json")
            elif path == "/api/preview.png":
                data = _preview_png(url.query)
                name = "splitframe.png" if "full=1" in url.query else None
                self._send(data, "image/png", download=name)
            elif path == "/api/export.gif":
                spec, _ = spec_from_query(url.query, preview=True)
                with tempfile.TemporaryDirectory() as td:
                    out = export(spec, Path(td) / "out.gif", gif_fps=15)
                    data = out.read_bytes()
                self._send(data, "image/gif", download=f"splitframe-{spec.layout}.gif")
            else:
                self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
        except (ValueError, RuntimeError) as exc:
            self._send(str(exc).encode(), "text/plain", HTTPStatus.BAD_REQUEST)


def make_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), StudioHandler)


def launch_studio(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    server = make_server(host, port)
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"splitframe studio: {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
