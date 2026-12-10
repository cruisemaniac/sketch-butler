"""Replay a simulated run through forward kinematics and draw what the pen
actually touched, on top of the fake overhead image. This is the check
that the IK, the paper fit and the planner agree, before any hardware.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .calibration import table_to_pixels
from .kinematics import ARM_JOINTS, SO101Kinematics


def pen_contacts(butler, plan, touch_mm: float = 0.6):
    """Table points (mm) where the simulated pen tip was at or below paper height."""
    kin = SO101Kinematics(tool_offset_mm=butler.cfg.draw.pen_offset_mm)
    z_paper = butler.cfg.draw.z_down_mm + touch_mm
    pts, tips = [], []
    for _, joints, _ in butler.backend.log:
        p, a = kin.fk([joints[n] for n in ARM_JOINTS])
        tips.append(p)
        if p[2] <= z_paper:
            pts.append(p[:2])
    return np.array(pts), np.array(tips)


def plot_pen_path(butler, plan, overhead: np.ndarray, H: np.ndarray, out: Path) -> Path:
    contacts, tips = pen_contacts(butler, plan)
    vis = overhead.copy()
    corners = table_to_pixels(H, plan.placement.corners()).astype(np.int32)
    cv2.polylines(vis, [corners], True, (0, 0, 255), 1, cv2.LINE_AA)
    if len(tips):
        tp = table_to_pixels(H, tips[:, :2]).astype(np.int32)
        for a, b in zip(tp[:-1], tp[1:]):
            cv2.line(vis, tuple(map(int, a)), tuple(map(int, b)), (200, 200, 120), 1)
    if len(contacts):
        for u, v in table_to_pixels(H, contacts).astype(int):
            cv2.circle(vis, (int(u), int(v)), 1, (20, 20, 20), -1)
    lowest = float(tips[:, 2].min()) if len(tips) else float("nan")
    cv2.putText(vis, f"pen contacts: {len(contacts)}  lowest tip z: {lowest:.1f} mm", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.imwrite(str(out), vis)
    return out
