"""Procedural documentary demo plates.

Every plate is generated from a seed with NumPy, so the CLI, tests, proof sheet
and studio all work with zero external assets. Plates are rendered oversized and
fitted to each panel with a cover crop, which leaves headroom for Ken Burns moves.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class PlateSpec:
    name: str
    kind: str
    title: str


PLATES: dict[str, PlateSpec] = {
    "harbour-1962": PlateSpec("harbour-1962", "harbour-archive", "Archival harbour, 1962"),
    "harbour-2026": PlateSpec("harbour-2026", "harbour-modern", "Restored waterfront, 2026"),
    "ridge-dawn": PlateSpec("ridge-dawn", "mountains", "Alpine ridge at dawn"),
    "dunes-dusk": PlateSpec("dunes-dusk", "dunes", "Desert dunes at dusk"),
    "coast-aerial": PlateSpec("coast-aerial", "coast", "Aerial coastline"),
    "forest-mist": PlateSpec("forest-mist", "forest", "Misty conifer forest"),
    "city-night": PlateSpec("city-night", "city", "City skyline at night"),
    "archive-map": PlateSpec("archive-map", "map", "Survey map detail"),
}

DEMO_PLATES: dict[str, list[str]] = {
    "side-by-side": ["harbour-1962", "harbour-2026"],
    "before-after-wipe": ["harbour-1962", "harbour-2026"],
    "diagonal-split": ["ridge-dawn", "dunes-dusk"],
    "triptych": ["forest-mist", "ridge-dawn", "coast-aerial"],
    "quad-grid": ["ridge-dawn", "forest-mist", "coast-aerial", "city-night"],
    "pip-editorial": ["coast-aerial", "archive-map"],
}


def _grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    return np.broadcast_to(y, (h, w)).copy(), np.broadcast_to(x, (h, w)).copy()


def _value_noise(h: int, w: int, cells: int, rng: np.random.Generator) -> np.ndarray:
    gh = max(2, cells)
    gw = max(2, round(cells * w / h))
    g = rng.random((gh + 1, gw + 1), dtype=np.float32)
    ys = np.linspace(0, gh, h, endpoint=False, dtype=np.float32)
    xs = np.linspace(0, gw, w, endpoint=False, dtype=np.float32)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    fy = ys - y0
    fx = xs - x0
    fy = fy * fy * (3 - 2 * fy)
    fx = fx * fx * (3 - 2 * fx)
    a = g[y0][:, x0]
    b = g[y0][:, x0 + 1]
    c = g[y0 + 1][:, x0]
    d = g[y0 + 1][:, x0 + 1]
    top = a + (b - a) * fx[None, :]
    bot = c + (d - c) * fx[None, :]
    return top + (bot - top) * fy[:, None]


def _fbm(h: int, w: int, rng: np.random.Generator, octaves: int = 5, base: int = 3) -> np.ndarray:
    out = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    total = 0.0
    for o in range(octaves):
        out += amp * _value_noise(h, w, base * (2**o), rng)
        total += amp
        amp *= 0.5
    return out / total


def _ridgeline(w: int, rng: np.random.Generator, rough: float, peaks: int) -> np.ndarray:
    x = np.linspace(0, 1, w, dtype=np.float32)
    line = np.zeros(w, dtype=np.float32)
    for k in range(1, peaks + 1):
        line += (rng.uniform(0.4, 1.0) / k**rough) * np.sin(2 * np.pi * k * x * rng.uniform(0.6, 1.4) + rng.uniform(0, 6.28))
    line -= line.min()
    return line / max(line.max(), 1e-6)


def _vgrad(y: np.ndarray, stops: list[tuple[float, tuple[int, int, int]]]) -> np.ndarray:
    pos = np.array([s[0] for s in stops], dtype=np.float32)
    cols = np.array([s[1] for s in stops], dtype=np.float32)
    out = np.empty((*y.shape, 3), dtype=np.float32)
    for c in range(3):
        out[..., c] = np.interp(y, pos, cols[:, c])
    return out


def _smooth_edge(dist: np.ndarray, px: float = 1.2) -> np.ndarray:
    return np.clip(0.5 + dist / px, 0.0, 1.0)


def _blend(dst: np.ndarray, src: np.ndarray, a: np.ndarray) -> np.ndarray:
    if src.ndim == 1:
        src = src[None, None, :]
    return dst * (1 - a[..., None]) + src * a[..., None]


def _grain(img: np.ndarray, rng: np.random.Generator, amount: float) -> np.ndarray:
    g = rng.normal(0, amount, img.shape[:2]).astype(np.float32)
    return img + g[..., None]


def _vignette(img: np.ndarray, strength: float = 0.35) -> np.ndarray:
    h, w = img.shape[:2]
    y, x = _grid(h, w)
    r = np.sqrt(((x - 0.5) * 1.15) ** 2 + (y - 0.5) ** 2) / 0.72
    v = 1 - strength * np.clip(r, 0, 1) ** 2.2
    return img * v[..., None]


def _finish(img: np.ndarray, rng: np.random.Generator, grain: float = 4.0, vig: float = 0.35) -> Image.Image:
    img = _vignette(img, vig)
    img = _grain(img, rng, grain)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")


# ---------------------------------------------------------------- scenes


def _mountains(h: int, w: int, rng: np.random.Generator, warm: bool = True) -> np.ndarray:
    y, x = _grid(h, w)
    if warm:
        img = _vgrad(y, [(0.0, (38, 52, 92)), (0.28, (118, 104, 140)), (0.5, (232, 150, 112)), (0.62, (250, 206, 150))])
    else:
        img = _vgrad(y, [(0.0, (20, 40, 70)), (0.45, (90, 130, 170)), (0.62, (190, 210, 220))])
    # sun glow
    sx, sy = 0.68, 0.47
    d = np.sqrt(((x - sx) * w / h) ** 2 + (y - sy) ** 2)
    glow = np.exp(-(d**2) / 0.012)
    img = img + glow[..., None] * np.array([90, 70, 40], np.float32)
    disc = _smooth_edge((0.028 - d) * h)
    img = _blend(img, np.array([255, 238, 200], np.float32), disc)
    # clouds
    cl = _fbm(h, w, rng, 5, 2)
    band = np.exp(-((y - 0.3) ** 2) / 0.02)
    ca = np.clip((cl - 0.52) * 3.0, 0, 1) * band * 0.55
    img = _blend(img, np.array([236, 190, 170], np.float32), ca)

    layers = [
        (0.50, 0.16, (128, 118, 150), 0.7),
        (0.58, 0.18, (92, 82, 120), 0.8),
        (0.68, 0.20, (58, 52, 84), 0.9),
        (0.80, 0.16, (30, 28, 46), 1.0),
    ]
    for base, amp, col, rough in layers:
        ridge = _ridgeline(w, rng, rough, 7)
        top = base - amp * ridge
        dist = (y - top[None, :]) * h
        m = _smooth_edge(dist)
        # atmospheric haze near the ridge tops of far layers
        shade = np.clip((y - top[None, :]) * 3.0, 0, 1)
        c = np.array(col, np.float32)
        layer = c[None, None, :] * (1 - 0.25 * (1 - shade))[..., None]
        img = _blend(img, layer, m)
        # snow caps on nearer ridges
        if rough >= 0.8:
            snow_line = top + 0.035 + 0.02 * _ridgeline(w, rng, 0.5, 12)
            snow = m * _smooth_edge((snow_line[None, :] - y) * h) * np.clip((ridge[None, :] - 0.35) * 3, 0, 1)
            img = _blend(img, np.array([222, 214, 224], np.float32) * (0.7 + 0.3 * rough), snow * 0.85)
    # mist band in valley
    mist = np.exp(-((y - 0.74) ** 2) / 0.002) * 0.35
    img = _blend(img, np.array([200, 180, 190], np.float32), mist)
    return img


def _dunes(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    y, x = _grid(h, w)
    img = _vgrad(y, [(0.0, (62, 44, 92)), (0.3, (176, 92, 110)), (0.5, (244, 160, 96)), (0.62, (252, 206, 140))])
    sx, sy = 0.3, 0.5
    d = np.sqrt(((x - sx) * w / h) ** 2 + (y - sy) ** 2)
    img = img + np.exp(-(d**2) / 0.02)[..., None] * np.array([80, 50, 20], np.float32)
    img = _blend(img, np.array([255, 226, 170], np.float32), _smooth_edge((0.035 - d) * h))
    xs = np.linspace(0, 1, w, dtype=np.float32)
    layers = [
        (0.60, 0.05, (214, 150, 104), (176, 112, 82)),
        (0.68, 0.07, (196, 124, 84), (140, 80, 64)),
        (0.79, 0.08, (160, 92, 66), (98, 54, 50)),
        (0.90, 0.07, (110, 60, 52), (58, 34, 40)),
    ]
    for base, amp, lit, shade in layers:
        ph = rng.uniform(0, 6.28)
        crest = base - amp * (0.6 * np.sin(2 * np.pi * 1.3 * xs + ph) + 0.4 * np.sin(2 * np.pi * 2.7 * xs + ph * 1.7))
        # crest slope for lighting
        slope = np.gradient(crest)
        dist = (y - crest[None, :]) * h
        m = _smooth_edge(dist)
        t = np.clip((y - crest[None, :]) / 0.18, 0, 1)
        lightside = np.clip(0.5 - slope[None, :] * 40, 0, 1)
        c_lit = np.array(lit, np.float32)
        c_sh = np.array(shade, np.float32)
        col = c_sh[None, None] * (1 - lightside[..., None]) + c_lit[None, None] * lightside[..., None]
        col = col * (1 - 0.35 * t)[..., None]
        img = _blend(img, col, m)
        # bright rim along crest
        rim = np.exp(-(dist**2) / (2.0**2)) * (dist > -1) * m
        img = img + rim[..., None] * np.array([40, 30, 18], np.float32)
    # ripple texture
    rip = np.sin((x * 140 + y * 30) * 2 * np.pi) * 0.5 + 0.5
    ground = (y > 0.62).astype(np.float32)
    img = img + (rip * ground * 4.0)[..., None]
    return img


def _coast(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    y, x = _grid(h, w)
    depth = _fbm(h, w, rng, 5, 3)
    # diagonal shoreline: land lower-left, sea upper-right
    s = (x * 0.8 + (1 - y) * 0.9) + (depth - 0.5) * 0.35
    shore = 0.78
    sea_d = np.clip((s - shore) / 0.6, 0, 1)
    shallow = np.array([62, 178, 176], np.float32)
    deep = np.array([10, 48, 92], np.float32)
    sea = shallow[None, None] * (1 - sea_d[..., None] ** 0.6) + deep[None, None] * sea_d[..., None] ** 0.6
    waves = _fbm(h, w, rng, 4, 12)
    sea = sea + ((waves - 0.5) * 26 * (1 - sea_d))[..., None]
    # land
    veg = _fbm(h, w, rng, 6, 5)
    grass = np.array([84, 112, 62], np.float32)
    scrub = np.array([120, 124, 70], np.float32)
    rock = np.array([150, 136, 110], np.float32)
    land = grass[None, None] * (1 - veg[..., None]) + scrub[None, None] * veg[..., None]
    beach_t = np.clip((shore - s) / 0.05, 0, 1)
    land = _blend(land, np.array([222, 204, 164], np.float32), 1 - beach_t)
    land = _blend(land, rock, np.clip((veg - 0.62) * 4, 0, 1) * beach_t * 0.6)
    land_m = _smooth_edge((shore - s) * h * 0.8)
    img = _blend(sea, land, land_m)
    # surf line
    surf = np.exp(-(((s - shore) * h * 0.8) ** 2) / 6.0) * np.clip((waves - 0.3) * 2, 0, 1)
    img = _blend(img, np.array([240, 248, 246], np.float32), surf * 0.9)
    # winding road / track on land
    return img


def _forest(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    y, _x = _grid(h, w)
    img = _vgrad(y, [(0.0, (196, 208, 204)), (0.5, (150, 170, 168)), (1.0, (70, 88, 84))])
    layers = [
        (0.30, 0.30, (120, 140, 138), 26),
        (0.40, 0.36, (82, 108, 104), 20),
        (0.52, 0.42, (46, 70, 66), 14),
        (0.66, 0.50, (20, 36, 34), 9),
    ]
    for base, height, col, count in layers:
        xs = np.arange(w)
        mask = np.zeros((h, w), dtype=np.float32)
        for _ in range(count):
            cx = rng.uniform(-0.03, 1.03) * w
            th = height * rng.uniform(0.75, 1.15) * h
            top = base * h - th * rng.uniform(0.0, 0.25)
            bw = th * rng.uniform(0.16, 0.24)
            rel = np.clip((y * h - top) / max(th, 1), 0, 1)
            half = bw * rel**0.85
            # jagged branch tiers
            tier = 0.75 + 0.25 * np.abs(np.sin(rel * np.pi * rng.uniform(6, 10)))
            dx = np.abs(xs[None, :] - cx)
            tree = _smooth_edge(half * tier - dx) * (y * h >= top)
            mask = np.maximum(mask, tree)
            trunk = (dx < bw * 0.05) & (y * h > top + th * 0.9)
            mask = np.maximum(mask, trunk.astype(np.float32))
        img = _blend(img, np.array(col, np.float32), mask)
        mist = np.exp(-((y - base - 0.12) ** 2) / 0.004) * 0.45
        img = _blend(img, np.array([186, 198, 196], np.float32), mist)
    # ground
    g = _smooth_edge((y - 0.93) * h)
    img = _blend(img, np.array([14, 24, 22], np.float32), g)
    return img


def _city(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    y, _x = _grid(h, w)
    img = _vgrad(y, [(0.0, (8, 12, 30)), (0.45, (26, 34, 70)), (0.7, (92, 62, 92)), (0.8, (150, 86, 90))])
    stars = rng.random((h, w)) > 0.9985
    img = _blend(img, np.array([220, 225, 240], np.float32), stars.astype(np.float32) * (y < 0.4))
    horizon = 0.80

    def skyline(count: int, hmin: float, hmax: float, col: tuple[int, int, int], windows: bool, wcol):
        nonlocal img
        mask = np.zeros((h, w), dtype=np.float32)
        win = np.zeros((h, w), dtype=np.float32)
        cx = -0.02
        while cx < 1.02:
            bw = rng.uniform(0.025, 0.07)
            bh = rng.uniform(hmin, hmax)
            x0, x1 = cx * w, (cx + bw) * w
            top = (horizon - bh) * h
            inside = (np.arange(w)[None, :] >= x0) & (np.arange(w)[None, :] < x1) & (y * h >= top) & (y <= horizon + 0.02)
            mask = np.maximum(mask, inside.astype(np.float32))
            if rng.random() < 0.3:  # antenna / spire
                sp = (np.abs(np.arange(w)[None, :] - (x0 + x1) / 2) < 1.5) & (y * h >= top - 0.06 * h) & (y * h < top)
                mask = np.maximum(mask, sp.astype(np.float32))
            if windows:
                cols = max(2, int(bw * w / 7))
                rows = max(2, int(bh * h / 9))
                gx = ((np.arange(w)[None, :] - x0) / max(x1 - x0, 1) * cols) % 1.0
                gy = ((y * h - top) / max(bh * h, 1) * rows) % 1.0
                lit = rng.random((rows + 1, cols + 1)) < 0.45
                ci = np.clip(((np.arange(w)[None, :] - x0) / max(x1 - x0, 1) * cols).astype(int), 0, cols)
                ri = np.clip(((y * h - top) / max(bh * h, 1) * rows).astype(int), 0, rows)
                cell = lit[ri, np.broadcast_to(ci, (h, w))]
                wmask = (gx > 0.3) & (gx < 0.75) & (gy > 0.3) & (gy < 0.7) & inside & cell & (y * h > top + 3)
                win = np.maximum(win, wmask.astype(np.float32))
            cx += bw + rng.uniform(0.004, 0.015)
        img = _blend(img, np.array(col, np.float32), mask)
        if windows:
            img = _blend(img, np.array(wcol, np.float32), win)

    skyline(0, 0.18, 0.42, (34, 38, 66), False, None)
    skyline(0, 0.12, 0.34, (18, 20, 38), True, (255, 206, 130))
    skyline(0, 0.06, 0.2, (8, 9, 18), True, (255, 190, 110))
    # water reflection
    water = (y > horizon).astype(np.float32)
    refl = img[::-1]
    ripple = np.sin(y * h * 0.9) * 0.5 + 0.5
    img = _blend(img, refl * 0.55 + np.array([6, 8, 20], np.float32), water * (0.55 + 0.2 * ripple))
    return img


def _harbour(h: int, w: int, rng: np.random.Generator, modern: bool) -> np.ndarray:
    y, x = _grid(h, w)
    horizon = 0.56
    if modern:
        img = _vgrad(y, [(0.0, (64, 130, 196)), (0.35, (130, 180, 222)), (horizon, (214, 226, 232))])
        sx, sy = 0.78, 0.16
        d = np.sqrt(((x - sx) * w / h) ** 2 + (y - sy) ** 2)
        img = img + np.exp(-(d**2) / 0.01)[..., None] * np.array([40, 38, 30], np.float32)
        cl = _fbm(h, w, rng, 5, 3)
        ca = np.clip((cl - 0.55) * 3.5, 0, 1) * np.exp(-((y - 0.22) ** 2) / 0.03)
        img = _blend(img, np.array([248, 250, 252], np.float32), ca * 0.85)
    else:
        img = _vgrad(y, [(0.0, (176, 168, 150)), (0.35, (206, 198, 178)), (horizon, (226, 218, 198))])
        cl = _fbm(h, w, rng, 4, 3)
        ca = np.clip((cl - 0.5) * 2.5, 0, 1) * np.exp(-((y - 0.25) ** 2) / 0.04)
        img = _blend(img, np.array([160, 152, 134], np.float32), ca * 0.5)

    xs = np.arange(w)
    # distant hills across the bay
    hill = 0.50 - 0.05 * _ridgeline(w, rng, 0.9, 4)
    hm = _smooth_edge((y - hill[None, :]) * h) * _smooth_edge((horizon - y) * h)
    img = _blend(img, np.array([78, 104, 96] if modern else [150, 144, 128], np.float32), hm * 0.9)

    # buildings along the quay
    cx = -0.02
    palette_m = [(226, 222, 210), (190, 84, 62), (70, 110, 140), (214, 196, 160), (96, 100, 108), (236, 236, 232)]
    palette_a = [(150, 142, 124), (120, 112, 98), (170, 160, 140), (100, 94, 82), (136, 128, 112)]
    quay_top = 0.50
    while cx < 1.02:
        bw = rng.uniform(0.06, 0.12)
        bh = rng.uniform(0.14, 0.26) if modern else rng.uniform(0.08, 0.17)
        x0, x1 = cx * w, (cx + bw) * w
        top = (quay_top + 0.06 - bh) * h
        if modern and rng.random() < 0.35:
            bh = rng.uniform(0.28, 0.40)
            top = (quay_top + 0.06 - bh) * h
        inside = (xs[None, :] >= x0) & (xs[None, :] < x1) & (y * h >= top) & (y < (quay_top + 0.06) * h)
        pal = palette_m if modern else palette_a
        col = np.array(pal[rng.integers(len(pal))], np.float32)
        img = _blend(img, col, inside.astype(np.float32))
        # shaded side
        side = inside & (xs[None, :] > x1 - bw * w * 0.22)
        img = _blend(img, col * 0.78, side.astype(np.float32))
        # roof line
        roof = inside & (y * h < top + 3)
        img = _blend(img, col * 0.6, roof.astype(np.float32))
        # windows grid
        cols = max(2, int(bw * w / (16 if modern else 13)))
        rows = max(2, int(((quay_top + 0.06) * h - top) / (18 if modern else 15)))
        fx = ((xs[None, :] - x0) / max(x1 - x0, 1) * cols) % 1.0
        fy = ((y * h - top) / max((quay_top + 0.06) * h - top, 1) * rows) % 1.0
        wm = inside & (fx > 0.28) & (fx < 0.72) & (fy > 0.3) & (fy < 0.72) & (y * h > top + 6)
        if modern:
            wc = np.array([70, 110, 140], np.float32) if col.mean() > 180 else np.array([170, 206, 226], np.float32)
        else:
            wc = np.array([58, 54, 48], np.float32)
        img = _blend(img, wc, wm.astype(np.float32))
        # pitched roof for archive warehouses
        if not modern:
            cxm = (x0 + x1) / 2
            rh = bh * h * 0.22
            tri = (y * h >= top - rh * (1 - np.abs(xs[None, :] - cxm) / max((x1 - x0) / 2, 1))) & (y * h < top) & (xs[None, :] >= x0) & (xs[None, :] < x1)
            img = _blend(img, np.array([84, 76, 66], np.float32), tri.astype(np.float32))
        cx += bw + rng.uniform(0.0, 0.008)

    # quay wall
    q0, q1 = quay_top + 0.06, quay_top + 0.11
    qm = (y >= q0) & (y < q1)
    img = _blend(img, np.array([150, 146, 138] if modern else [112, 104, 92], np.float32), qm.astype(np.float32))
    blocks = ((x * w / 28).astype(int) % 2 == 0).astype(np.float32)
    img = img - (qm * blocks * 8)[..., None]

    if not modern:
        # sailing ship with masts in the harbour
        for mx in (0.22, 0.34, 0.46):
            mast = (np.abs(xs[None, :] - mx * w) < 1.5) & (y > 0.30) & (y < 0.66)
            img = _blend(img, np.array([40, 36, 32], np.float32), mast.astype(np.float32))
        yard = (y > 0.36) & (y < 0.365) & (x > 0.19) & (x < 0.49)
        img = _blend(img, np.array([40, 36, 32], np.float32), yard.astype(np.float32))
        hull_top = 0.64
        hull = (y >= hull_top) & (y < 0.71) & (x > 0.16 + (y - hull_top) * 0.3) & (x < 0.52 - (y - hull_top) * 0.3)
        img = _blend(img, np.array([46, 40, 34], np.float32), hull.astype(np.float32))
        stripe = hull & (y > 0.665) & (y < 0.675)
        img = _blend(img, np.array([190, 182, 160], np.float32), stripe.astype(np.float32))
    else:
        # sailboats
        for bx, bs in ((0.3, 1.0), (0.62, 0.7)):
            sail = (x > bx) & (x < bx + 0.05 * bs) & (y > 0.60 - 0.12 * bs + (x - bx) * 1.6) & (y < 0.665)
            img = _blend(img, np.array([250, 250, 248], np.float32), sail.astype(np.float32))
            hull = (y >= 0.665) & (y < 0.68) & (x > bx - 0.01) & (x < bx + 0.06 * bs)
            img = _blend(img, np.array([40, 44, 52], np.float32), hull.astype(np.float32))

    # water
    water_top = q1
    wm = _smooth_edge((y - water_top) * h)
    rows = np.clip((2 * water_top * h - np.arange(h)).astype(int), 0, h - 1)
    above = img[rows]
    rip = _fbm(h, w, rng, 4, 10)
    ripple = np.sin(y * h * 0.55 + rip * 8) * 0.5 + 0.5
    if modern:
        base = _vgrad(y, [(water_top, (70, 130, 160)), (1.0, (22, 62, 96))])
    else:
        base = _vgrad(y, [(water_top, (150, 144, 126)), (1.0, (92, 86, 74))])
    water = base * 0.55 + above * 0.45
    water = water + ((ripple - 0.5) * 22)[..., None]
    img = _blend(img, water, wm)

    if not modern:
        img = _sepia(img, rng)
    return img


def _sepia(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    lum = img @ np.array([0.299, 0.587, 0.114], np.float32)
    lum = 128 + (lum - 128) * 0.82  # faded contrast
    tone = np.stack([lum * 1.08 + 18, lum * 0.94 + 8, lum * 0.72 - 4], axis=-1)
    h, w = lum.shape
    # uneven aging blotches
    blot = _fbm(h, w, rng, 4, 2)
    tone = tone * (0.9 + 0.18 * blot)[..., None]
    # vignette heavier
    yy, xx = _grid(h, w)
    r = np.sqrt((xx - 0.5) ** 2 + (yy - 0.5) ** 2)
    tone = tone * (1 - 0.45 * np.clip(r / 0.7, 0, 1) ** 2)[..., None]
    # scratches
    for _ in range(7):
        sx = int(rng.uniform(0.05, 0.95) * w)
        y0 = int(rng.uniform(0, 0.5) * h)
        y1 = int(min(h, y0 + rng.uniform(0.2, 0.6) * h))
        drift = rng.uniform(-3, 3)
        for yy_ in range(y0, y1):
            xx_ = int(sx + drift * (yy_ - y0) / max(y1 - y0, 1))
            if 0 <= xx_ < w:
                tone[yy_, xx_] += 40
    dust = rng.random((h, w)) > 0.9992
    tone = _blend(tone, np.array([40, 32, 24], np.float32), dust.astype(np.float32))
    return tone


def _map(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    y, x = _grid(h, w)
    paper = np.array([226, 214, 184], np.float32)
    img = np.broadcast_to(paper, (h, w, 3)).copy()
    fib = _fbm(h, w, rng, 5, 6)
    img = img + ((fib - 0.5) * 18)[..., None]
    # sea wash on right
    coastf = 0.62 + 0.08 * np.sin(y[:, :1] * 9) + 0.04 * np.sin(y[:, :1] * 23 + 1)
    sea = _smooth_edge((x - coastf) * w)
    img = _blend(img, np.array([150, 184, 192], np.float32), sea * 0.75)
    # contour lines
    field = _fbm(h, w, rng, 5, 3)
    for lvl_i, lvl in enumerate(np.linspace(0.3, 0.75, 9)):
        band = np.abs(field - lvl)
        line = np.exp(-(band**2) / (0.0000016 * (3 if lvl_i % 3 else 9)))
        col = np.array([120, 84, 52], np.float32)
        img = _blend(img, col, line * (1 - sea) * (0.55 if lvl_i % 3 else 0.85))
    # graticule
    gx = ((x * 8) % 1.0)
    gy = ((y * 6) % 1.0)
    grid = (gx < 0.006) | (gy < 0.009)
    img = _blend(img, np.array([90, 80, 64], np.float32), grid.astype(np.float32) * 0.35)
    # route in red dashed
    route_y = 0.55 + 0.18 * np.sin(x * 5.0 + 0.5)
    rd = np.abs(y - route_y) * h
    dash = ((x * 40) % 1.0) < 0.6
    img = _blend(img, np.array([176, 48, 40], np.float32), np.exp(-(rd**2) / 3.0) * dash)
    # border frame
    b = (x < 0.03) | (x > 0.97) | (y < 0.045) | (y > 0.955)
    b2 = ((np.abs(x - 0.03) < 0.004) | (np.abs(x - 0.97) < 0.004) | (np.abs(y - 0.045) < 0.006) | (np.abs(y - 0.955) < 0.006))
    img = _blend(img, np.array([70, 56, 40], np.float32), b2.astype(np.float32) * 0.8)
    _ = b
    return img


def render_plate(name: str, width: int = 1280, height: int = 720, seed: int | None = None) -> Image.Image:
    """Render a built-in procedural documentary plate as an RGB image (cached)."""
    return _render_plate_cached(name, int(width), int(height), seed).copy()


@lru_cache(maxsize=64)
def _render_plate_cached(name: str, width: int, height: int, seed: int | None) -> Image.Image:
    if name not in PLATES:
        raise ValueError(f"Unknown plate {name!r}. Choose from: {', '.join(PLATES)}")
    kind = PLATES[name].kind
    rng = np.random.default_rng(seed if seed is not None else zlib.crc32(name.encode()))
    if kind == "mountains":
        img = _mountains(height, width, rng)
        return _finish(img, rng, 3.5, 0.35)
    if kind == "dunes":
        return _finish(_dunes(height, width, rng), rng, 3.5, 0.3)
    if kind == "coast":
        return _finish(_coast(height, width, rng), rng, 3.0, 0.3)
    if kind == "forest":
        return _finish(_forest(height, width, rng), rng, 3.5, 0.4)
    if kind == "city":
        return _finish(_city(height, width, rng), rng, 3.0, 0.4)
    if kind == "harbour-archive":
        return _finish(_harbour(height, width, rng, modern=False), rng, 7.0, 0.1)
    if kind == "harbour-modern":
        return _finish(_harbour(height, width, rng, modern=True), rng, 2.5, 0.25)
    if kind == "map":
        return _finish(_map(height, width, rng), rng, 3.0, 0.3)
    raise ValueError(kind)


def plate_names() -> list[str]:
    return list(PLATES)
