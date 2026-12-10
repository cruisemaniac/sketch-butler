"""Synthetic overhead camera images, so calibration and paper finding can
be tested before the arm and camera arrive.

The fake camera looks straight down with a known scale and a small
perspective tilt. It draws the four ArUco markers at their configured
table positions and a sheet of paper at any pose.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np


def true_homography(px_per_mm: float = 1.45, origin_px: Tuple[float, float] = (330.0, 670.0), tilt: float = 2e-5) -> np.ndarray:
    """Table mm -> pixels for the fake camera (x forward = image up, y left = image left)."""
    # u = ox - y*s, v = oy - x*s, plus a little perspective
    A = np.array(
        [[0.0, -px_per_mm, origin_px[0] + 220 * px_per_mm], [-px_per_mm, 0.0, origin_px[1]], [tilt, 0.0, 1.0]]
    )
    return A


def _project(Hm: np.ndarray, pts_mm: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts_mm, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, Hm).reshape(-1, 2)


def render(
    markers_mm: Dict[int, Sequence[float]],
    paper_center_mm: Optional[Sequence[float]] = None,
    paper_size_mm: Tuple[float, float] = (210.0, 148.0),  # A5 landscape
    paper_angle_deg: float = 0.0,
    marker_size_mm: float = 40.0,
    image_size: Tuple[int, int] = (1280, 720),  # the Logitech's 720p
    dict_name: str = "DICT_4X4_50",
    Hm: Optional[np.ndarray] = None,
    noise: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (BGR image, true mm->px homography)."""
    Hm = true_homography() if Hm is None else Hm
    w, h = image_size
    img = np.full((h, w, 3), (70, 85, 95), np.uint8)  # dark wooden table
    if paper_center_mm is not None:
        a = math.radians(paper_angle_deg)
        ux, uy = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        hw, hh = paper_size_mm[0] / 2, paper_size_mm[1] / 2
        c = np.asarray(paper_center_mm, float)
        corners = [c + ux * sx * hw + uy * sy * hh for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        px = _project(Hm, np.array(corners)).astype(np.int32)
        cv2.fillConvexPoly(img, px, (235, 238, 240), cv2.LINE_AA)
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(getattr(aruco, dict_name))
    for mid, (x, y) in markers_mm.items():
        tile = 120
        m = aruco.generateImageMarker(dictionary, int(mid), tile)
        m = cv2.copyMakeBorder(m, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
        half = marker_size_mm / 2 * (tile + 40) / tile
        src = np.array([[0, 0], [tile + 40, 0], [tile + 40, tile + 40], [0, tile + 40]], np.float32)
        # marker image "up" faces +x on the table
        dst_mm = np.array([[x + half, y + half], [x + half, y - half], [x - half, y - half], [x - half, y + half]])
        dst = _project(Hm, dst_mm).astype(np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(cv2.cvtColor(m, cv2.COLOR_GRAY2BGR), M, (w, h), borderValue=(0, 0, 0))
        mask = cv2.warpPerspective(np.full((tile + 40, tile + 40), 255, np.uint8), M, (w, h))
        img[mask > 0] = warped[mask > 0]
    if noise:
        rng = np.random.default_rng(1)
        img = np.clip(img.astype(np.float32) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img, Hm
