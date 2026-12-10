"""Forward and inverse kinematics for the SO-101, straight from its URDF.

Conventions used everywhere in Sketch Butler:

* Lengths are millimetres, angles are radians.
* The *table frame* sits on the table surface directly below the arm's
  base axis: x points forward (away from the base, toward the paper),
  y points to the arm's left, z points up.
* The *tool point* is the pen tip (or the gripper's grasp point when no
  pen is held). It is the URDF's ``gripper_frame_link`` pushed further
  along the tool's approach axis by ``tool_offset_mm``.

The SO-101 has five arm joints. Five joints can place a point (3 DOF) and
aim the approach axis (2 DOF), but cannot also set the roll about that
axis freely, which is why the solver only asks for a position and an
approach direction. For drawing and top-down grasps that direction is
straight down.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ARM_JOINTS: Tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)

DOWN = np.array([0.0, 0.0, -1.0])


def _rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    C = 1 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ]
    )


def _homogeneous(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = rot
    t[:3, 3] = trans
    return t


@dataclass
class UrdfJoint:
    name: str
    kind: str
    parent: str
    child: str
    origin: np.ndarray  # 4x4, metres
    axis: np.ndarray
    lower: float = -math.pi
    upper: float = math.pi


def load_urdf_chain(
    urdf_path: Optional[Path] = None,
    tip_link: str = "gripper_frame_link",
) -> List[UrdfJoint]:
    """Return the joints from the root link to ``tip_link``, in order."""
    if urdf_path is None:
        urdf_path = Path(str(resources.files("sketch_butler") / "assets" / "so101.urdf"))
    root = ET.parse(urdf_path).getroot()
    by_child: Dict[str, UrdfJoint] = {}
    for j in root.findall("joint"):
        origin = j.find("origin")
        xyz = [float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
        rpy = [float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
        axis_el = j.find("axis")
        axis = np.array([float(v) for v in (axis_el.get("xyz") if axis_el is not None else "1 0 0").split()])
        limit = j.find("limit")
        joint = UrdfJoint(
            name=j.get("name"),
            kind=j.get("type"),
            parent=j.find("parent").get("link"),
            child=j.find("child").get("link"),
            origin=_homogeneous(_rpy_matrix(*rpy), np.array(xyz)),
            axis=axis,
        )
        if limit is not None:
            joint.lower = float(limit.get("lower", -math.pi))
            joint.upper = float(limit.get("upper", math.pi))
        by_child[joint.child] = joint
    chain: List[UrdfJoint] = []
    link = tip_link
    while link in by_child:
        joint = by_child[link]
        chain.append(joint)
        link = joint.parent
    if not chain:
        raise ValueError(f"link {tip_link!r} not found in {urdf_path}")
    return list(reversed(chain))


@dataclass
class IKResult:
    joints: Dict[str, float]
    position_error_mm: float
    angle_error_deg: float
    ok: bool
    iterations: int


@dataclass
class SO101Kinematics:
    """URDF-based FK/IK in the table frame.

    ``base_height_mm`` is how far the URDF ``base_link`` origin sits above
    the table surface (0 when the arm is clamped flat on the table, which
    is how the URDF models it). ``tool_offset_mm`` is how far the pen tip
    sticks out past the URDF's gripper frame along the approach axis.
    """

    tool_offset_mm: float = 0.0
    base_height_mm: float = 0.0
    base_yaw_rad: float = 0.0
    urdf_path: Optional[Path] = None
    joint_margin_rad: float = math.radians(3)
    chain: List[UrdfJoint] = field(init=False)

    def __post_init__(self) -> None:
        self.chain = load_urdf_chain(self.urdf_path)
        names = [j.name for j in self.chain if j.kind == "revolute"]
        if tuple(names) != ARM_JOINTS:
            raise ValueError(f"unexpected joint chain {names}")
        self._revolute = [j for j in self.chain if j.kind == "revolute"]
        self.lower = np.array([j.lower for j in self._revolute]) + self.joint_margin_rad
        self.upper = np.array([j.upper for j in self._revolute]) - self.joint_margin_rad
        self._base = _homogeneous(
            _axis_angle(np.array([0.0, 0, 1]), self.base_yaw_rad),
            np.array([0.0, 0.0, self.base_height_mm / 1000.0]),
        )
        self._urdf_forward = self._find_urdf_forward()

    # ------------------------------------------------------------------ FK
    def _fk_matrix(self, q: Sequence[float]) -> np.ndarray:
        t = self._base.copy()
        i = 0
        for joint in self.chain:
            t = t @ joint.origin
            if joint.kind == "revolute":
                t = t @ _homogeneous(_axis_angle(joint.axis, q[i]), np.zeros(3))
                i += 1
        return t

    def _find_urdf_forward(self) -> np.ndarray:
        """Rotation that maps URDF base axes to table axes (x = forward).

        The URDF does not promise which horizontal axis the arm reaches
        along, so measure it: at q = 0 the tool sits somewhere in front of
        the base, and that horizontal direction becomes +x.
        """
        tip = self._fk_matrix(np.zeros(5))[:3, 3]
        heading = math.atan2(tip[1], tip[0])
        return _axis_angle(np.array([0.0, 0, 1]), -heading)

    def fk(self, q: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        """Return (tool point in table mm, approach axis unit vector)."""
        t = self._fk_matrix(q)
        approach = t[:3, 2]
        point_m = t[:3, 3] + approach * (self.tool_offset_mm / 1000.0)
        point_mm = self._urdf_forward @ (point_m * 1000.0)
        return point_mm, self._urdf_forward @ approach

    def fk_dict(self, joints: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray]:
        return self.fk([joints[n] for n in ARM_JOINTS])

    # ------------------------------------------------------------------ IK
    def ik(
        self,
        target_mm: Sequence[float],
        approach: Optional[Sequence[float]] = DOWN,
        seed: Optional[Sequence[float]] = None,
        max_iter: int = 200,
        tol_mm: float = 0.2,
        tol_deg: float = 1.0,
        wrist_roll: Optional[float] = None,
    ) -> IKResult:
        """Damped least squares on position plus approach direction.

        ``approach=None`` solves for position only. ``wrist_roll`` pins the
        roll joint (handy for keeping the gripper jaws square to an object);
        otherwise roll keeps its seed value, since it does not move the
        tool point or the approach axis.
        """
        target = np.asarray(target_mm, dtype=float)
        want_dir = None if approach is None else np.asarray(approach, float) / np.linalg.norm(approach)
        q = np.array(seed if seed is not None else self.default_seed(target), dtype=float)
        if wrist_roll is not None:
            q[4] = wrist_roll
        active = [0, 1, 2, 3]  # roll never helps position or approach
        lam = 5.0
        best = None
        for it in range(max_iter):
            err = self._error(q, target, want_dir)
            pos_err = float(np.linalg.norm(err[:3]))
            ang_err = float(np.degrees(np.linalg.norm(err[3:]) / 100.0)) if want_dir is not None else 0.0
            score = pos_err + ang_err
            if best is None or score < best[0]:
                best = (score, q.copy(), pos_err, ang_err, it)
            if pos_err < tol_mm and ang_err < tol_deg:
                break
            jac = self._jacobian(q, target, want_dir, active)
            jt = jac.T
            dq = jt @ np.linalg.solve(jac @ jt + (lam ** 2) * np.eye(jac.shape[0]), -err)
            q_new = q.copy()
            q_new[active] += np.clip(dq, -0.2, 0.2)
            q_new = np.clip(q_new, self.lower, self.upper)
            new_score = np.linalg.norm(self._error(q_new, target, want_dir))
            if new_score < np.linalg.norm(err):
                q = q_new
                lam = max(lam * 0.5, 0.05)
            else:
                lam = min(lam * 3.0, 500.0)
        _, q, pos_err, ang_err, its = best
        return IKResult(
            joints=dict(zip(ARM_JOINTS, map(float, q))),
            position_error_mm=pos_err,
            angle_error_deg=ang_err,
            ok=pos_err < max(tol_mm * 5, 1.0) and ang_err < max(tol_deg * 3, 2.0),
            iterations=its,
        )

    def _error(self, q: np.ndarray, target: np.ndarray, want_dir: Optional[np.ndarray]) -> np.ndarray:
        p, a = self.fk(q)
        pos = p - target
        if want_dir is None:
            return pos
        # 100 mm of "lever" turns an angle error into millimetres so both
        # halves of the error vector weigh about the same.
        return np.concatenate([pos, (a - want_dir) * 100.0])

    def _jacobian(self, q, target, want_dir, active, eps=1e-5) -> np.ndarray:
        base = self._error(q, target, want_dir)
        jac = np.zeros((base.size, len(active)))
        for k, i in enumerate(active):
            dq = q.copy()
            dq[i] += eps
            jac[:, k] = (self._error(dq, target, want_dir) - base) / eps
        return jac

    def default_seed(self, target: np.ndarray) -> np.ndarray:
        """An elbow-up, wrist-down guess that converges for table targets."""
        pan = math.atan2(target[1], target[0]) * self._pan_sign()
        return np.clip(np.array([pan, -0.3, 0.6, 1.2, 0.0]), self.lower, self.upper)

    def _pan_sign(self) -> float:
        p0, _ = self.fk([0, 0, 0, 0, 0])
        p1, _ = self.fk([0.1, 0, 0, 0, 0])
        return 1.0 if math.atan2(p1[1], p1[0]) > math.atan2(p0[1], p0[0]) else -1.0

    # ----------------------------------------------------------- helpers
    def reach_map(
        self,
        xs: Iterable[float],
        ys: Iterable[float],
        z_mm: float,
        approach: Optional[Sequence[float]] = DOWN,
    ) -> np.ndarray:
        """Boolean grid: True where IK finds the pose. Rows follow ``ys``."""
        xs, ys = list(xs), list(ys)
        out = np.zeros((len(ys), len(xs)), dtype=bool)
        seed = None
        for r, y in enumerate(ys):
            for c, x in enumerate(xs):
                res = self.ik((x, y, z_mm), approach=approach, seed=seed)
                out[r, c] = res.ok
                seed = [res.joints[n] for n in ARM_JOINTS] if res.ok else None
        return out
