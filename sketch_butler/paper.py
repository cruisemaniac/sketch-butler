"""Paper anywhere: find the sheet, then fit the drawing to it.

The overhead camera finds the largest bright quadrilateral, the homography
turns its corners into table millimetres, and :func:`fit_drawing` picks
the biggest square that sits on the sheet (with a margin), lines up with
its edges, and stays inside the ring the pen can reach straight down.
The picture's top points to whichever paper edge faces the arm, so the
portrait reads the right way up for the person across the table.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .calibration import pixels_to_table


@dataclass
class Placement:
    """Where the 0..1 picture square lands on the table."""

    center: np.ndarray  # table mm
    up: np.ndarray  # unit vector: direction of the picture's top
    size_mm: float

    @property
    def right(self) -> np.ndarray:
        return np.array([self.up[1], -self.up[0]])

    def map(self, pts01: np.ndarray) -> np.ndarray:
        """0..1 image coords (x right, y down) to table mm."""
        pts01 = np.asarray(pts01, float)
        u = (pts01[..., 0:1] - 0.5) * self.size_mm
        v = (pts01[..., 1:2] - 0.5) * self.size_mm
        return self.center + u * self.right - v * self.up

    def corners(self) -> np.ndarray:
        return self.map(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float))

    def describe(self) -> str:
        ang = math.degrees(math.atan2(self.up[1], self.up[0]))
        return f"{self.size_mm:.0f} mm square at ({self.center[0]:.0f}, {self.center[1]:.0f}) mm, top at {ang:.0f} deg"


@dataclass
class Paper:
    corners_mm: np.ndarray  # (4, 2), in order around the sheet

    @property
    def center(self) -> np.ndarray:
        return self.corners_mm.mean(axis=0)

    def axes(self) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """Unit edge directions and side lengths (a along edge 0-1, b along 1-2)."""
        c = self.corners_mm
        e1 = (c[1] - c[0] + c[2] - c[3]) / 2
        e2 = (c[2] - c[1] + c[3] - c[0]) / 2
        return e1 / np.linalg.norm(e1), e2 / np.linalg.norm(e2), float(np.linalg.norm(e1)), float(np.linalg.norm(e2))


def _marker_mask(gray: np.ndarray, dict_name: str = "DICT_4X4_50") -> np.ndarray:
    """Mask (255 = ignore) over the calibration markers and their white borders."""
    mask = np.zeros_like(gray)
    aruco = cv2.aruco
    det = aruco.ArucoDetector(aruco.getPredefinedDictionary(getattr(aruco, dict_name)), aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    for c in corners or []:
        quad = c.reshape(4, 2)
        centre = quad.mean(axis=0)
        grown = centre + (quad - centre) * 1.9  # black square plus its white margin
        cv2.fillConvexPoly(mask, grown.astype(np.int32), 255)
    return mask


def find_paper_pixels(frame: np.ndarray, min_area_frac: float = 0.005) -> Optional[np.ndarray]:
    """Corners (4, 2) of the largest bright quadrilateral, in pixels.

    The ArUco markers are white-bordered too, so they are masked out first;
    a sheet that touches a marker still comes out as one quadrilateral
    because the corners come from the convex hull.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th[_marker_mask(gray) > 0] = 0
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape
    best = None
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        area = cv2.contourArea(c)
        if area < min_area_frac * h * w:
            break
        hull = cv2.convexHull(c)
        peri = cv2.arcLength(hull, True)
        for eps in (0.02, 0.03, 0.05, 0.08):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                best = approx.reshape(4, 2).astype(float)
                break
        if best is None:
            # a sheet partly hidden (e.g. by the arm): use its min-area box
            best = cv2.boxPoints(cv2.minAreaRect(hull)).astype(float)
        break
    return best


def find_paper(frame: np.ndarray, H: np.ndarray) -> Optional[Paper]:
    px = find_paper_pixels(frame)
    if px is None:
        return None
    mm = pixels_to_table(H, px)
    # order corners counter-clockwise around the centre
    c = mm.mean(axis=0)
    order = np.argsort(np.arctan2(mm[:, 1] - c[1], mm[:, 0] - c[0]))
    return Paper(mm[order])


@dataclass
class ReachRing:
    """Where the pen can point straight down: r_min <= |xy| <= r_max, |pan| <= pan_max."""

    r_min: float
    r_max: float
    pan_max: float

    def contains(self, pts: np.ndarray) -> bool:
        pts = np.atleast_2d(pts)
        r = np.linalg.norm(pts, axis=1)
        pan = np.abs(np.arctan2(pts[:, 1], pts[:, 0]))
        return bool(np.all(r >= self.r_min) and np.all(r <= self.r_max) and np.all(pan <= self.pan_max))

    def contains_square(self, pl: Placement, samples: int = 9) -> bool:
        t = np.linspace(0, 1, samples)
        edge = np.concatenate(
            [np.stack([t, np.zeros_like(t)], 1), np.stack([t, np.ones_like(t)], 1),
             np.stack([np.zeros_like(t), t], 1), np.stack([np.ones_like(t), t], 1)]
        )
        return self.contains(pl.map(edge))


def measure_reach(kin, z_low: float, z_high: float, margin_mm: float = 8.0) -> ReachRing:
    """Probe the IK along the x axis at both pen heights."""
    rs = np.arange(40.0, 400.0, 2.5)
    ok = [r for r in rs if kin.ik((r, 0.0, z_low)).ok and kin.ik((r, 0.0, z_high)).ok]
    if not ok:
        raise RuntimeError("pen cannot reach the table straight down; check pen_offset_mm")
    pan_max = float(min(abs(kin.lower[0]), abs(kin.upper[0])))
    return ReachRing(min(ok) + margin_mm, max(ok) - margin_mm, pan_max - 0.05)


def _up_vector(paper: Paper) -> np.ndarray:
    """The paper edge direction that points most toward the arm base."""
    a, b, _, _ = paper.axes()
    to_base = -paper.center / max(np.linalg.norm(paper.center), 1e-6)
    cands = [a, -a, b, -b]
    return max(cands, key=lambda v: float(v @ to_base))


def fit_drawing(
    paper: Paper,
    reach: ReachRing,
    margin_mm: float = 12.0,
    max_size_mm: float = 160.0,
    min_size_mm: float = 60.0,
) -> Placement:
    """Biggest square on the paper and inside the reach ring."""
    up = _up_vector(paper)
    right = np.array([up[1], -up[0]])
    a, b, la, lb = paper.axes()
    # extent of the paper along up/right
    def extent(v):
        return la if abs(v @ a) > abs(v @ b) else lb

    usable_up = extent(up) - 2 * margin_mm
    usable_right = extent(right) - 2 * margin_mm
    biggest = min(max_size_mm, usable_up, usable_right)
    if biggest < min_size_mm:
        raise ValueError(f"paper too small: room for {biggest:.0f} mm, need {min_size_mm:.0f} mm")
    for size in np.arange(biggest, min_size_mm - 1e-6, -5.0):
        # slide the square over the paper, nearest-to-paper-centre first
        su = (usable_up - size) / 2
        sr = (usable_right - size) / 2
        offs = [(du, dr) for du in np.linspace(-su, su, 7) for dr in np.linspace(-sr, sr, 7)]
        offs.sort(key=lambda o: o[0] ** 2 + o[1] ** 2)
        for du, dr in offs:
            pl = Placement(paper.center + du * up + dr * right, up, float(size))
            if reach.contains_square(pl):
                return pl
    raise ValueError("the arm can't reach enough of the paper; slide it closer to the arm")


def fixed_placement(center: Sequence[float], angle_deg: float, size_mm: float) -> Placement:
    a = math.radians(angle_deg)
    return Placement(np.asarray(center, float), np.array([math.cos(a), math.sin(a)]), size_mm)
