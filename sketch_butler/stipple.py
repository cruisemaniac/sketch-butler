"""Stippling: a photo as pen dots, for the retro look.

Weighted Voronoi stippling (Secord 2002), done on a pixel grid: dots
start where the picture is dark, then a few Lloyd steps move each dot to
the darkness-weighted centre of the pixels nearest to it. Dark areas end
up dense, light areas sparse, and the dots spread evenly without clumps.

The pen-colour split (one dot layer per pen) is ready for multi-colour
swaps later; with one black pen everything is one layer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .lineart import crop_face, load_image, remove_background

log = logging.getLogger(__name__)


@dataclass
class StippleParams:
    work_px: int = 300
    dots: int = 1800
    iterations: int = 12
    gamma: float = 1.6  # >1 pushes dots into the darks, more contrast
    white_cutoff: float = 0.12  # density below this counts as paper
    remove_background: bool = True
    face_margin: float = 0.6
    seed: int = 7


def density_map(img: np.ndarray, prm: StippleParams) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    d = 1.0 - gray.astype(np.float32) / 255.0
    d = np.clip((d - prm.white_cutoff) / (1 - prm.white_cutoff), 0, 1) ** prm.gamma
    # edges carry likeness: add a little edge darkness back in
    edges = cv2.Canny(gray, 60, 140).astype(np.float32) / 255.0
    d = np.clip(d + 0.35 * cv2.GaussianBlur(edges, (0, 0), 1.0), 0, 1)
    return d


def stipple(density: np.ndarray, n: int, iterations: int = 12, seed: int = 7) -> np.ndarray:
    """Return (n, 2) dot positions in pixel coords (x, y)."""
    rng = np.random.default_rng(seed)
    h, w = density.shape
    ys, xs = np.nonzero(density > 1e-3)
    wts = density[ys, xs].astype(np.float64)
    if len(wts) == 0 or n == 0:
        return np.zeros((0, 2))
    pix = np.stack([xs, ys], 1).astype(np.float64) + 0.5
    pick = rng.choice(len(wts), size=min(n, len(wts)), replace=False, p=wts / wts.sum())
    pts = pix[pick] + rng.uniform(-0.5, 0.5, (len(pick), 2))
    for _ in range(iterations):
        _, owner = cKDTree(pts).query(pix)
        wsum = np.bincount(owner, weights=wts, minlength=len(pts))
        cx = np.bincount(owner, weights=wts * pix[:, 0], minlength=len(pts))
        cy = np.bincount(owner, weights=wts * pix[:, 1], minlength=len(pts))
        keep = wsum > 0
        pts[keep] = np.stack([cx[keep] / wsum[keep], cy[keep] / wsum[keep]], 1)
    return pts


def order_dots(pts: np.ndarray, start: Sequence[float] = (0.0, 0.0)) -> np.ndarray:
    """Greedy nearest-neighbour tour (KD-tree, so it is fast for thousands)."""
    if len(pts) == 0:
        return pts
    tree = cKDTree(pts)
    visited = np.zeros(len(pts), bool)
    order = []
    cur = np.asarray(start, float)
    for _ in range(len(pts)):
        k = 8
        while True:
            dist, idx = tree.query(cur, k=min(k, len(pts)))
            idx = np.atleast_1d(idx)
            free = [i for i in idx if not visited[i]]
            if free or k >= len(pts):
                break
            k *= 4
        if not free:
            free = list(np.nonzero(~visited)[0])
            free.sort(key=lambda i: np.linalg.norm(pts[i] - cur))
        i = free[0]
        visited[i] = True
        order.append(i)
        cur = pts[i]
    return pts[order]


def photo_to_dots(image, prm: Optional[StippleParams] = None) -> tuple[List[np.ndarray], np.ndarray]:
    """Dots in 0..1 units (one array per pen layer) and the density map."""
    prm = prm or StippleParams()
    img = load_image(image)
    if prm.remove_background:
        img = remove_background(img)
    img = crop_face(img, prm.face_margin)
    scale = prm.work_px / max(img.shape[:2])
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    dens = density_map(img, prm)
    pts = stipple(dens, prm.dots, prm.iterations, prm.seed)
    side = float(max(dens.shape))
    dots = order_dots(pts / side)
    log.info("stipple: %d dots", len(dots))
    return [dots], dens


def dotted_from_strokes(strokes: Sequence[np.ndarray], spacing: float) -> np.ndarray:
    """Dots spaced evenly along line-art strokes ("dotted lines" style)."""
    from .strokes import resample

    dots = [resample(s, spacing) for s in strokes if len(s) > 1]
    return np.vstack(dots) if dots else np.zeros((0, 2))


def render_dots(layers: Sequence[np.ndarray], path: str, px: int = 800, radius: int = 2, colors: Optional[Sequence[Sequence[int]]] = None) -> np.ndarray:
    img = np.full((px, px, 3), 255, np.uint8)
    for k, dots in enumerate(layers):
        rgb = colors[k] if colors else (20, 20, 20)
        bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
        for x, y in np.round(np.asarray(dots) * px).astype(int):
            cv2.circle(img, (int(x), int(y)), radius, bgr, -1, cv2.LINE_AA)
    cv2.imwrite(path, img)
    return img
