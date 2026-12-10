"""Colour dot printing: a photo as C, M, Y and K marker dots on a grid.

Like a newspaper print: split the picture into cyan, magenta, yellow and
black, dither each channel to on/off dots (Floyd-Steinberg error
diffusion), and draw one layer per pen. The eye mixes the colours back.

Each colour gets its own grid, rotated and offset a little (the classic
screen angles), so dots of different pens sit next to each other instead of
on top of each other. That also hides small arm misalignment between pen
swaps: a slight shift between layers reads as texture, not as an error.

Layers come back lightest first (Y, C, M, K), the drawing order: black
goes last so it lands crisply on top.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)

# Marker colours as drawn in previews (RGB), and each screen's angle.
INKS: Dict[str, Tuple[Tuple[int, int, int], float]] = {
    "yellow": ((245, 205, 0), 0.0),
    "cyan": ((0, 160, 225), 15.0),
    "magenta": ((225, 0, 130), 75.0),
    "black": ((25, 25, 25), 45.0),
}
ORDER = ("yellow", "cyan", "magenta", "black")


@dataclass
class CmykParams:
    pitch: float = 1.0 / 45  # grid spacing as a fraction of the drawing side (~2.7 mm at 120 mm)
    inks: Sequence[str] = field(default_factory=lambda: list(ORDER))
    gamma: float = 1.0  # >1 lightens mid-tones (fewer dots, faster)
    saturation: float = 1.6  # markers are bright; boosting colour keeps photos from going muddy
    black_gen: float = 1.0  # how much of the shared grey goes to the black pen
    max_dots: int = 6000


def to_cmyk(rgb01: np.ndarray, black_gen: float = 1.0) -> Dict[str, np.ndarray]:
    """RGB in 0..1 to ink coverage 0..1 per channel, with grey-component replacement.

    The grey shared by C, M and Y goes to the black pen and is taken out of
    the colours, so dark and grey areas use one pen instead of three. (The
    print-industry form divides by 1 - k, which puts the colours back at
    full strength under black: right for ink, wrong for felt-tip dots.)
    """
    c, m, y = 1 - rgb01[..., 0], 1 - rgb01[..., 1], 1 - rgb01[..., 2]
    k = np.minimum(np.minimum(c, m), y) * black_gen
    return {"cyan": c - k, "magenta": m - k, "yellow": y - k, "black": k}


def _screen_samples(cover: np.ndarray, pitch: float, angle_deg: float, offset: float) -> Tuple[np.ndarray, np.ndarray]:
    """Grid points (0..1 units) on a rotated screen, and coverage under each."""
    h, w = cover.shape
    n = int(np.ceil(1.5 / pitch))
    i, j = np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1))
    a = np.radians(angle_deg)
    gx = (i + offset) * pitch
    gy = (j + offset) * pitch
    x = 0.5 + gx * np.cos(a) - gy * np.sin(a)
    y = 0.5 + gx * np.sin(a) + gy * np.cos(a)
    inside = (x >= 0) & (x < 1) & (y >= 0) & (y < 1)
    vals = np.full(x.shape, np.nan)
    vals[inside] = cover[(y[inside] * h).astype(int), (x[inside] * w).astype(int)]
    return np.stack([x, y], -1), vals


def _dither(vals: np.ndarray) -> np.ndarray:
    """Floyd-Steinberg on the screen's own grid; NaN cells are outside the picture."""
    v = np.nan_to_num(vals.copy(), nan=0.0)
    on = np.zeros(v.shape, bool)
    valid = ~np.isnan(vals)
    H, W = v.shape
    for r in range(H):
        for c in range(W):
            if not valid[r, c]:
                continue
            old = v[r, c]
            on[r, c] = old >= 0.5
            err = old - (1.0 if on[r, c] else 0.0)
            if c + 1 < W:
                v[r, c + 1] += err * 7 / 16
            if r + 1 < H:
                if c > 0:
                    v[r + 1, c - 1] += err * 3 / 16
                v[r + 1, c] += err * 5 / 16
                if c + 1 < W:
                    v[r + 1, c + 1] += err * 1 / 16
    return on


def photo_to_cmyk_dots(image, prm: CmykParams | None = None) -> Tuple[List[np.ndarray], List[str], List[Tuple[int, int, int]]]:
    """Return (dot layers in 0..1 units, ink names, preview colours), lightest first."""
    from .stipple import order_dots
    from .lineart import load_image

    prm = prm or CmykParams()
    img = load_image(image)
    h, w = img.shape[:2]
    s = min(h, w)  # centre square crop
    img = img[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    img = cv2.resize(img, (400, 400), interpolation=cv2.INTER_AREA)
    if prm.saturation != 1.0:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(float)
        hsv[..., 1] = np.clip(hsv[..., 1] * prm.saturation, 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(float) / 255.0
    rgb = rgb ** (1.0 / prm.gamma)
    cover = to_cmyk(rgb, prm.black_gen)

    layers, names, colors = [], [], []
    for k, ink in enumerate(i for i in ORDER if i in prm.inks):
        color, angle = INKS[ink]
        pts, vals = _screen_samples(cover[ink], prm.pitch, angle, offset=0.25 * k)
        on = _dither(vals)
        dots = pts[on]
        if len(dots) == 0:
            continue
        layers.append(order_dots(dots))
        names.append(ink)
        colors.append(color)
    total = sum(len(L) for L in layers)
    if total > prm.max_dots:
        log.warning("cmyk: %d dots is a long print; raise the pitch or gamma to shorten it", total)
    log.info("cmyk: %s", ", ".join(f"{n} {len(L)}" for n, L in zip(names, layers)))
    return layers, names, colors
