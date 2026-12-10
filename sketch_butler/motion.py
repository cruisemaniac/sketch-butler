"""Cartesian moves on the table plane, built on IK plus the safety layer."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .calibration import CorrectionTable
from .kinematics import ARM_JOINTS, DOWN
from .safety import SafeArm, UnsafeTarget

log = logging.getLogger(__name__)


@dataclass
class CartesianMover:
    arm: SafeArm
    correction: Optional[CorrectionTable] = None

    def solve(self, p: Sequence[float], approach=DOWN, seed=None) -> np.ndarray:
        p = np.asarray(p, float)
        self.arm.check_point(p)
        target = p.copy()
        if self.correction is not None:
            target[:2] = self.correction.apply(target[0], target[1])
        seed = seed if seed is not None else self.arm._q
        res = self.arm.kin.ik(target, approach=approach, seed=seed)
        if not res.ok:
            # A far-away seed can trap the solver; retry from its default.
            res = self.arm.kin.ik(target, approach=approach)
        if not res.ok:
            raise UnsafeTarget(
                f"no IK solution for {np.round(p, 1).tolist()} mm "
                f"(err {res.position_error_mm:.1f} mm, {res.angle_error_deg:.1f} deg)"
            )
        return np.array([res.joints[n] for n in ARM_JOINTS])

    def move_to(self, p: Sequence[float], approach=DOWN, speed_scale: float = 1.0) -> None:
        """Joint-space move to a point (fast, path not straight)."""
        self.arm.move_joints(self.solve(p, approach), speed_scale=speed_scale)

    def line_to(self, p: Sequence[float], speed_mm_s: float, step_mm: float = 2.5, approach=DOWN) -> None:
        """Straight-line move of the tool point."""
        path = self.plan_line(self.arm.tool_position(), p, step_mm, approach)
        self.arm.stream_joints(path, dt=step_mm / speed_mm_s)

    def plan_line(self, a, b, step_mm: float, approach=DOWN) -> List[np.ndarray]:
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step_mm)))
        path, seed = [], self.arm._q
        for t in np.linspace(0, 1, n + 1)[1:]:
            q = self.solve(a + (b - a) * t, approach, seed=seed)
            path.append(q)
            seed = q
        return path

    def plan_polyline(self, points: Sequence[Sequence[float]], seed=None, approach=DOWN) -> List[np.ndarray]:
        """IK for every point of an already-resampled polyline."""
        path, seed = [], (self.arm._q if seed is None else seed)
        for p in points:
            q = self.solve(p, approach, seed=seed)
            path.append(q)
            seed = q
        return path
