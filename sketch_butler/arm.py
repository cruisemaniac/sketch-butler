"""Arm backends: an offline simulator and the Cyberwave twin.

Everything above this layer speaks URDF joint names in radians. A backend
only has to send a joint target, read the joints back, and move the
gripper. Never call a backend directly from a skill: go through
:class:`sketch_butler.safety.SafeArm`, which clamps, ramps and stops.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Tuple

from .config import ArmConfig

log = logging.getLogger(__name__)


class ArmBackend(Protocol):
    def send_joints(self, joints: Dict[str, float]) -> None: ...

    def read_joints(self) -> Dict[str, float]: ...

    def set_gripper(self, angle_rad: float) -> None: ...

    def close(self) -> None: ...


@dataclass
class SimArm:
    """Kinematic stand-in: joints go exactly where they are told.

    It records every command so a test or a plot can replay the motion.
    ``realtime=False`` skips sleeping, so a full portrait runs in seconds.
    """

    start: Dict[str, float]
    realtime: bool = False
    joints: Dict[str, float] = field(init=False)
    gripper: float = 0.0
    log: List[Tuple[float, Dict[str, float], float]] = field(default_factory=list)
    _clock: float = 0.0

    def __post_init__(self) -> None:
        self.joints = dict(self.start)

    def send_joints(self, joints: Dict[str, float]) -> None:
        self.joints.update(joints)
        self.log.append((self._clock, dict(self.joints), self.gripper))

    def read_joints(self) -> Dict[str, float]:
        return dict(self.joints)

    def set_gripper(self, angle_rad: float) -> None:
        self.gripper = angle_rad
        self.log.append((self._clock, dict(self.joints), self.gripper))

    def sleep(self, seconds: float) -> None:
        self._clock += seconds
        if self.realtime:
            time.sleep(seconds)

    def close(self) -> None:
        pass


class CyberwaveArm:
    """Drives the SO-101 twin through the Cyberwave Python SDK.

    The same code drives the browser playground, the MuJoCo sim and the
    real arm; ``ArmConfig.cyberwave_mode`` picks which. Needs
    ``CYBERWAVE_API_KEY`` in the environment (or ``cyberwave login``).
    """

    def __init__(self, cfg: ArmConfig):
        try:
            from cyberwave import Cyberwave
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("pip install cyberwave (or pip install -e '.[robot]')") from exc

        self.cfg = cfg
        self.cw = Cyberwave(environment_id=cfg.environment_id) if cfg.environment_id else Cyberwave()
        self.cw.affect(cfg.cyberwave_mode)
        if cfg.twin_id:
            self.twin = self.cw.twin(twin_id=cfg.twin_id)
        else:
            self.twin = self.cw.twin(cfg.asset, environment_id=cfg.environment_id)
        self._to_twin = dict(cfg.joint_names)
        self._from_twin = {v: k for k, v in self._to_twin.items()}
        log.info("Cyberwave twin ready (%s mode)", cfg.cyberwave_mode)

    def _convert_out(self, name: str, value: float) -> float:
        return value * self.cfg.joint_sign.get(name, 1.0) + self.cfg.joint_offset_rad.get(name, 0.0)

    def _convert_in(self, name: str, value: float) -> float:
        return (value - self.cfg.joint_offset_rad.get(name, 0.0)) * self.cfg.joint_sign.get(name, 1.0)

    def send_joints(self, joints: Dict[str, float]) -> None:
        payload = {self._to_twin[n]: self._convert_out(n, v) for n, v in joints.items()}
        self.twin.set_joints(payload)

    def read_joints(self) -> Dict[str, float]:
        view = self.twin.get_joints()
        out = {}
        for twin_name, value in dict(view).items():
            name = self._from_twin.get(twin_name)
            if name is not None:
                out[name] = self._convert_in(name, float(value))
        return out

    def set_gripper(self, angle_rad: float) -> None:
        self.twin.set_joints({self._to_twin["gripper"]: float(angle_rad)})

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)

    def close(self) -> None:
        disconnect = getattr(self.cw, "disconnect", None)
        if callable(disconnect):
            disconnect()


def make_backend(cfg: ArmConfig, realtime: bool = False) -> ArmBackend:
    if cfg.backend == "sim":
        return SimArm(start=dict(cfg.home_joints), realtime=realtime)
    if cfg.backend == "cyberwave":
        return CyberwaveArm(cfg)
    raise ValueError(f"unknown arm backend {cfg.backend!r}")
