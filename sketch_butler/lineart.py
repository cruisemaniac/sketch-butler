"""Photo to pen strokes.

Pipeline: (optional) background removal -> face crop -> XDoG line image ->
skeleton -> traced polylines -> simplify -> drop specks -> order strokes.
The output is a list of strokes in normalised units (0..1 square, y down,
like the image). :mod:`sketch_butler.strokes` scales them onto the paper.

Only OpenCV and NumPy are required. ``rembg`` is used when installed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)

Stroke = np.ndarray  # (N, 2) float, normalised 0..1


@dataclass
class LineArtParams:
    work_px: int = 420  # longest side of the working image
    sigma: float = 0.9
    k: float = 1.6
    p: float = 22.0
    eps: float = 0.12  # XDoG threshold; higher = fewer lines
    phi: float = 12.0
    min_stroke_px: float = 12.0
    simplify_px: float = 1.0
    face_margin: float = 0.6  # extra margin around the detected face
    remove_background: bool = True


def load_image(path_or_array) -> np.ndarray:
    if isinstance(path_or_array, np.ndarray):
        return path_or_array
    img = cv2.imread(str(path_or_array))
    if img is None:
        raise FileNotFoundError(path_or_array)
    return img


def remove_background(img: np.ndarray) -> np.ndarray:
    """White out the background with rembg when it is installed."""
    try:
        from rembg import remove  # type: ignore
    except ImportError:
        log.info("rembg not installed; keeping the background")
        return img
    rgba = remove(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    rgba = np.asarray(rgba)
    alpha = rgba[..., 3:4].astype(np.float32) / 255.0
    rgb = rgba[..., :3].astype(np.float32) * alpha + 255.0 * (1 - alpha)
    return cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)


def crop_face(img: np.ndarray, margin: float = 0.6) -> np.ndarray:
    """Square crop around the largest face; centre crop when none is found."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    faces = []
    cascade_path = getattr(getattr(cv2, "data", None), "haarcascades", None)
    if cascade_path:
        cascade = cv2.CascadeClassifier(cascade_path + "haarcascade_frontalface_default.xml")
        if not cascade.empty():
            faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(max(40, w // 10), max(40, h // 10)))
    if len(faces):
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        cx, cy = x + fw / 2, y + fh / 2 + fh * 0.15  # include chin and neck
        side = max(fw, fh) * (1 + 2 * margin)
    else:
        cx, cy, side = w / 2, h / 2, min(w, h)
    side = min(side, w, h)
    x0 = int(np.clip(cx - side / 2, 0, w - side))
    y0 = int(np.clip(cy - side / 2, 0, h - side))
    return img[y0 : y0 + int(side), x0 : x0 + int(side)]


def xdog(gray: np.ndarray, prm: LineArtParams) -> np.ndarray:
    """Extended difference of Gaussians. Returns a binary ink mask (True = ink)."""
    g = gray.astype(np.float32) / 255.0
    g1 = cv2.GaussianBlur(g, (0, 0), prm.sigma)
    g2 = cv2.GaussianBlur(g, (0, 0), prm.sigma * prm.k)
    d = (1 + prm.p) * g1 - prm.p * g2
    out = np.where(d >= prm.eps, 1.0, 1.0 + np.tanh(prm.phi * (d - prm.eps)))
    return out < 0.5


def skeletonize(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8) * 255
    if hasattr(cv2, "ximgproc"):
        return cv2.ximgproc.thinning(m) > 0
    # Morphological fallback (Zhang-Suen is nicer, but this is fine).
    skel = np.zeros_like(m)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while cv2.countNonZero(m):
        eroded = cv2.erode(m, element)
        opened = cv2.dilate(eroded, element)
        skel |= cv2.subtract(m, opened)
        m = eroded
    return skel > 0


_NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def trace_skeleton(skel: np.ndarray) -> List[np.ndarray]:
    """Walk a one-pixel-wide skeleton into polylines of (x, y) pixels."""
    h, w = skel.shape
    remaining = set(zip(*np.nonzero(skel)))

    def nbrs(p):
        r, c = p
        return [(r + dr, c + dc) for dr, dc in _NEIGHBOURS if (r + dr, c + dc) in remaining]

    strokes: List[np.ndarray] = []

    def walk(start):
        path = [start]
        remaining.discard(start)
        cur = start
        while True:
            nx = nbrs(cur)
            if not nx:
                break
            # prefer 4-connected steps, then keep going straight
            nx.sort(key=lambda q: abs(q[0] - cur[0]) + abs(q[1] - cur[1]))
            cur = nx[0]
            remaining.discard(cur)
            path.append(cur)
        return np.array([(c, r) for r, c in path], float)

    # endpoints first, so lines are traced end to end
    while remaining:
        ends = [p for p in remaining if len(nbrs(p)) == 1]
        if not ends:
            break
        for p in ends:
            if p in remaining:
                strokes.append(walk(p))
    while remaining:  # closed loops
        strokes.append(walk(next(iter(remaining))))
    return strokes


def simplify(stroke: np.ndarray, tol: float) -> np.ndarray:
    if len(stroke) < 3:
        return stroke
    approx = cv2.approxPolyDP(stroke.astype(np.float32).reshape(-1, 1, 2), tol, False)
    return approx.reshape(-1, 2).astype(float)


def stroke_length(s: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(s, axis=0), axis=1).sum()) if len(s) > 1 else 0.0


def merge_close(strokes: List[np.ndarray], gap: float) -> List[np.ndarray]:
    """Join strokes whose ends nearly touch, so the pen lifts less."""
    strokes = [s for s in strokes if len(s)]
    merged = True
    while merged:
        merged = False
        for i in range(len(strokes)):
            for j in range(len(strokes)):
                if i == j:
                    continue
                a, b = strokes[i], strokes[j]
                for bb in (b, b[::-1]):
                    if np.linalg.norm(a[-1] - bb[0]) <= gap:
                        strokes[i] = np.vstack([a, bb[1:]])
                        strokes.pop(j)
                        merged = True
                        break
                if merged:
                    break
            if merged:
                break
    return strokes


def order_strokes(strokes: List[np.ndarray], start: Sequence[float] = (0.0, 0.0)) -> List[np.ndarray]:
    """Greedy nearest neighbour, allowing each stroke to be reversed."""
    todo = list(strokes)
    out: List[np.ndarray] = []
    pos = np.asarray(start, float)
    while todo:
        best_i, best_rev, best_d = 0, False, float("inf")
        for i, s in enumerate(todo):
            d0 = np.linalg.norm(s[0] - pos)
            d1 = np.linalg.norm(s[-1] - pos)
            if d0 < best_d:
                best_i, best_rev, best_d = i, False, d0
            if d1 < best_d:
                best_i, best_rev, best_d = i, True, d1
        s = todo.pop(best_i)
        s = s[::-1] if best_rev else s
        out.append(s)
        pos = s[-1]
    return out


def photo_to_strokes(
    image,
    prm: Optional[LineArtParams] = None,
    target_strokes: Tuple[int, int] = (150, 400),
    auto_tune: bool = True,
) -> Tuple[List[Stroke], np.ndarray]:
    """Return (strokes in 0..1 units, the ink mask used) for a photo."""
    prm = prm or LineArtParams()
    img = load_image(image)
    if prm.remove_background:
        img = remove_background(img)
    img = crop_face(img, prm.face_margin)
    scale = prm.work_px / max(img.shape[:2])
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    eps = prm.eps
    strokes, mask = [], None
    for _ in range(8):
        mask = xdog(gray, LineArtParams(**{**prm.__dict__, "eps": eps}))
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
        raw = trace_skeleton(skeletonize(mask))
        strokes = [simplify(s, prm.simplify_px) for s in raw if stroke_length(s) >= prm.min_stroke_px]
        strokes = merge_close(strokes, gap=2.5) if len(strokes) < 1500 else strokes
        n = len(strokes)
        if not auto_tune or target_strokes[0] <= n <= target_strokes[1]:
            break
        # too many strokes -> raise threshold (less ink), too few -> lower it
        eps = eps * (0.75 if n < target_strokes[0] else 1.3)
    side = float(max(gray.shape))
    norm = [s / side for s in strokes]
    log.info("line art: %d strokes, eps %.3f", len(norm), eps)
    return order_strokes(norm), mask
