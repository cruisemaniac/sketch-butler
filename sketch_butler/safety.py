"""The safety layer. "The LLM is the brain; safety is your code."

Every motion in Sketch Butler goes through :class:`SafeArm`:

* targets are checked against the table-frame workspace box before any
  motion starts (no validation, no motion);
* joint targets are clamped to the URDF limits;
* motion is ramped: a target is split into steps no bigger than
  ``max_step_rad`` and sent at a rate that respects the speed cap;
* a slow zone near a detected hand lowers the speed cap;
* a stop flag (spoken "stop", Ctrl-C, a failed check) halts at the next
  step and raises :class:`EmergencyStop`.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Sequence

import numpy as np

from .config import ArmConfig, SafetyConfig
from .kinematics import ARM_JOINTS, SO101Kinematics

log = logging.getLogger(__name__)


class EmergencyStop(RuntimeError):
    """Raised when the stop flag is set mid-motion."""


class UnsafeTarget(ValueError):
    """Raised before moving when a target fails validation."""


@dataclass
class SafeArm:
    backend: object
    kin: SO101Kinematics
    arm_cfg: ArmConfig
    cfg: SafetyConfig
    stop_event: threading.Event = field(default_factory=threading.Event)
    hand_position_mm: Optional[Callable[[], Optional[Sequence[float]]]] = None

    def __post_init__(self) -> None:
        self.lower = self.kin.lower
        self.upper = self.kin.upper
        self._q = self._read()

    # ----------------------------------------------------------- state
    def _read(self) -> np.ndarray:
        joints = self.backend.read_joints()
        return np.array([joints.get(n, self.arm_cfg.home_joints[n]) for n in ARM_JOINTS])

    @property
    def joints(self) -> Dict[str, float]:
        return dict(zip(ARM_JOINTS, map(float, self._q)))

    def tool_position(self) -> np.ndarray:
        return self.kin.fk(self._q)[0]

    def stop(self) -> None:
        log.warning("STOP requested")
        self.stop_event.set()

    def reset_stop(self) -> None:
        self.stop_event.clear()

    def _sleep(self, seconds: float) -> None:
        sleeper = getattr(self.backend, "sleep", None)
        if sleeper is not None:
            sleeper(seconds)

    # ------------------------------------------------------ validation
    def check_point(self, p: Sequence[float]) -> None:
        lo = np.array(self.cfg.workspace_min_mm)
        hi = np.array(self.cfg.workspace_max_mm)
        p = np.asarray(p, float)
        if np.any(p < lo) or np.any(p > hi):
            raise UnsafeTarget(f"target {np.round(p, 1).tolist()} mm is outside the workspace box")
        if p[2] < self.cfg.min_tool_z_mm:
            raise UnsafeTarget(f"target z {p[2]:.1f} mm is below the table")

    def check_joints(self, q: Sequence[float]) -> np.ndarray:
        q = np.asarray(q, float)
        if not np.all(np.isfinite(q)):
            raise UnsafeTarget("non-finite joint target")
        clamped = np.clip(q, self.lower, self.upper)
        if np.max(np.abs(clamped - q)) > 0.05:
            raise UnsafeTarget(f"joint target outside limits: {np.round(q, 3).tolist()}")
        return clamped

    # ---------------------------------------------------------- motion
    def _speed_cap(self) -> float:
        cap = self.cfg.max_joint_speed_rad_s
        if self.hand_position_mm is not None:
            hand = self.hand_position_mm()
            if hand is not None:
                d = np.linalg.norm(self.tool_position()[:2] - np.asarray(hand, float)[:2])
                if d < self.cfg.hand_slow_radius_mm:
                    cap = min(cap, self.cfg.slow_zone_speed_rad_s)
        return cap

    def move_joints(self, target: Sequence[float] | Dict[str, float], speed_scale: float = 1.0) -> None:
        """Ramp from the current joints to ``target`` (radians)."""
        if isinstance(target, dict):
            target = [target[n] for n in ARM_JOINTS]
        goal = self.check_joints(target)
        self.check_point(self.kin.fk(goal)[0])
        start = self._q.copy()
        delta = goal - start
        biggest = float(np.max(np.abs(delta)))
        steps = max(1, int(np.ceil(biggest / self.cfg.max_step_rad)))
        for i in range(1, steps + 1):
            if self.stop_event.is_set():
                raise EmergencyStop("stopped")
            q = start + delta * (i / steps)
            step_size = float(np.max(np.abs(q - self._q)))
            cap = self._speed_cap() * max(min(speed_scale, 1.0), 0.05)
            self.backend.send_joints(dict(zip(ARM_JOINTS, map(float, q))))
            self._q = q
            self._sleep(max(step_size / cap, 1.0 / self.arm_cfg.command_rate_hz))

    def stream_joints(self, path: Sequence[Sequence[float]], dt: float) -> None:
        """Send a dense, pre-validated joint path at a fixed period.

        Used for drawing, where waypoints are already 2 to 3 mm apart. Any
        jump bigger than ``max_step_rad`` is ramped instead of sent raw.
        """
        for q in path:
            if self.stop_event.is_set():
                raise EmergencyStop("stopped")
            q = np.asarray(q, float)
            if float(np.max(np.abs(q - self._q))) > self.cfg.max_step_rad:
                self.move_joints(q)
                continue
            q = self.check_joints(q)
            self.backend.send_joints(dict(zip(ARM_JOINTS, map(float, q))))
            self._q = q
            self._sleep(dt)

    def gripper(self, angle_rad: float) -> None:
        if self.stop_event.is_set():
            raise EmergencyStop("stopped")
        self.backend.set_gripper(angle_rad)
        self._sleep(0.6)

    def home(self) -> None:
        """Go home. Clears a stop first, so it also recovers after one."""
        self.reset_stop()
        self.move_joints(self.arm_cfg.home_joints, speed_scale=0.6)
