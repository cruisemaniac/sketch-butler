"""Table calibration: overhead pixels to table millimetres, and the
measured-error correction table for the arm.

Two separate things are calibrated:

1. **Camera to table.** Four printed ArUco markers taped at known table
   positions give a homography from overhead-camera pixels to table mm.
2. **Arm to table.** The arm touches a 3 x 3 grid of targets; you measure
   where the pen actually landed. The differences become a bilinear
   correction that is added to every commanded x, y.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------- camera


def _aruco():
    import cv2

    if not hasattr(cv2, "aruco"):
        raise RuntimeError("needs opencv-contrib-python (cv2.aruco)")
    return cv2, cv2.aruco


def detect_markers(image: np.ndarray, dict_name: str = "DICT_4X4_50") -> Dict[int, np.ndarray]:
    """Return {marker id: centre pixel (u, v)}."""
    cv2, aruco = _aruco()
    dictionary = aruco.getPredefinedDictionary(getattr(aruco, dict_name))
    detector = aruco.ArucoDetector(dictionary, aruco.DetectorParameters())
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    corners, ids, _ = detector.detectMarkers(gray)
    found: Dict[int, np.ndarray] = {}
    if ids is None:
        return found
    for c, i in zip(corners, ids.flatten()):
        found[int(i)] = c.reshape(4, 2).mean(axis=0)
    return found


def compute_homography(
    image: np.ndarray, markers_mm: Dict[int, Sequence[float]], dict_name: str = "DICT_4X4_50"
) -> Tuple[np.ndarray, float]:
    """Homography from pixels to table mm, and its mean reprojection error in mm."""
    import cv2

    found = detect_markers(image, dict_name)
    ids = [i for i in markers_mm if i in found]
    if len(ids) < 4:
        raise RuntimeError(f"saw markers {sorted(found)}, need all of {sorted(markers_mm)}")
    src = np.array([found[i] for i in ids], np.float32)
    dst = np.array([markers_mm[i] for i in ids], np.float32)
    H, _ = cv2.findHomography(src, dst)
    err = np.linalg.norm(pixels_to_table(H, src) - dst, axis=1).mean()
    return H, float(err)


def pixels_to_table(H: np.ndarray, uv: np.ndarray) -> np.ndarray:
    import cv2

    pts = np.asarray(uv, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def table_to_pixels(H: np.ndarray, xy: np.ndarray) -> np.ndarray:
    import cv2

    pts = np.asarray(xy, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, np.linalg.inv(H)).reshape(-1, 2)


def make_marker_sheet(path: str, ids: Sequence[int] = (0, 1, 2, 3), size_px: int = 400, dict_name: str = "DICT_4X4_50") -> None:
    """Write a printable PNG with the markers (cut them out, tape them down)."""
    cv2, aruco = _aruco()
    dictionary = aruco.getPredefinedDictionary(getattr(aruco, dict_name))
    pad = size_px // 4
    sheet = np.full((size_px + 2 * pad, (size_px + 2 * pad) * len(ids)), 255, np.uint8)
    for k, i in enumerate(ids):
        m = aruco.generateImageMarker(dictionary, int(i), size_px)
        x0 = k * (size_px + 2 * pad) + pad
        sheet[pad : pad + size_px, x0 : x0 + size_px] = m
        cv2.putText(sheet, f"id {i}", (x0, size_px + pad + pad // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2)
    cv2.imwrite(path, sheet)


# ------------------------------------------------------------------ arm


@dataclass
class CorrectionTable:
    """Bilinear correction over a measured grid.

    ``commanded`` and ``measured`` are (N, 2) arrays in table mm, from the
    grid-touch test: where you asked the pen to go and where it landed.
    ``apply`` returns the point to command so the pen lands at (x, y).
    """

    commanded: np.ndarray
    measured: np.ndarray
    xs: np.ndarray = field(init=False)
    ys: np.ndarray = field(init=False)
    dx: np.ndarray = field(init=False)
    dy: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.commanded = np.asarray(self.commanded, float)
        self.measured = np.asarray(self.measured, float)
        self.xs = np.unique(self.commanded[:, 0])
        self.ys = np.unique(self.commanded[:, 1])
        if len(self.xs) * len(self.ys) != len(self.commanded):
            raise ValueError("correction grid must be a full rectangular grid")
        err = self.commanded - self.measured  # add this to hit the target
        self.dx = np.zeros((len(self.ys), len(self.xs)))
        self.dy = np.zeros_like(self.dx)
        for (cx, cy), (ex, ey) in zip(self.commanded, err):
            r, c = int(np.where(self.ys == cy)[0][0]), int(np.where(self.xs == cx)[0][0])
            self.dx[r, c], self.dy[r, c] = ex, ey

    def _interp(self, grid: np.ndarray, x: float, y: float) -> float:
        x = float(np.clip(x, self.xs[0], self.xs[-1]))
        y = float(np.clip(y, self.ys[0], self.ys[-1]))
        c = int(np.clip(np.searchsorted(self.xs, x) - 1, 0, len(self.xs) - 2))
        r = int(np.clip(np.searchsorted(self.ys, y) - 1, 0, len(self.ys) - 2))
        tx = (x - self.xs[c]) / (self.xs[c + 1] - self.xs[c])
        ty = (y - self.ys[r]) / (self.ys[r + 1] - self.ys[r])
        top = grid[r, c] * (1 - tx) + grid[r, c + 1] * tx
        bot = grid[r + 1, c] * (1 - tx) + grid[r + 1, c + 1] * tx
        return top * (1 - ty) + bot * ty

    def apply(self, x: float, y: float) -> np.ndarray:
        return np.array([x + self._interp(self.dx, x, y), y + self._interp(self.dy, x, y)])

    def mean_error_mm(self) -> float:
        return float(np.linalg.norm(self.commanded - self.measured, axis=1).mean())

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            json.dumps({"commanded": self.commanded.tolist(), "measured": self.measured.tolist()}, indent=2)
        )

    @classmethod
    def load(cls, path: str | Path) -> Optional["CorrectionTable"]:
        p = Path(path)
        if not p.exists():
            return None
        data = json.loads(p.read_text())
        return cls(np.array(data["commanded"]), np.array(data["measured"]))


def grid_targets(center: Sequence[float], size_mm: float, n: int = 3) -> List[Tuple[float, float]]:
    half = size_mm / 2
    xs = np.linspace(center[0] - half, center[0] + half, n)
    ys = np.linspace(center[1] - half, center[1] + half, n)
    return [(float(x), float(y)) for y in ys for x in xs]
