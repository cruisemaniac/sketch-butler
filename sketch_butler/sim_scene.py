"""Build the drawing table inside the Cyberwave simulator.

The real setup is an overhead webcam, four ArUco markers taped to the table
and a sheet of paper dropped anywhere. Cyberwave's catalog has all three as
simulated objects, so the same vision code can run against the MuJoCo sim
before the arm arrives:

* ``cyberwave/standard-cam``: a virtual RGB camera twin, mounted overhead.
* ``cyberwave/fiducial_marker``: flat ArUco plates (DICT_4X4_50, ids 0-3)
  at the same table positions as the printed sheet (``camera.aruco_markers_mm``).
* ``cyberwave/cube``: a thin white box as the paper, at any position and angle.

Everything is placed in the *table frame* (mm, x forward from the arm base,
y to its left) and converted to Cyberwave world metres using the SO-101
twin's own pose, so the scene follows the arm wherever it sits.

Created object ids are kept in ``calibration/sim_scene.json``; running
``butler sim-setup`` again moves the existing objects instead of adding
duplicates.

Cost: twins and primitives are free. The camera only renders while a MuJoCo
simulation runs, which Cyberwave bills at 0.01 credits a minute (the free
plan has 50 credits a month, about 80 hours).
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

log = logging.getLogger(__name__)

CAMERA_ASSET = "cyberwave/standard-cam"
MARKER_TEMPLATE = "cyberwave/fiducial_marker"
PAPER_TEMPLATE = "cyberwave/cube"
CAMERA_NAME = "Sketch Butler overhead cam"


@dataclass
class SimSceneConfig:
    camera_xy_mm: List[float] = field(default_factory=lambda: [200.0, 0.0])
    camera_height_mm: float = 650.0
    # The camera asset's optical axis is not documented, so the pitch that
    # makes it look straight down is a setting; sim-setup tries the common
    # conventions when markers are not found (see CAMERA_PITCH_CANDIDATES).
    camera_pitch_deg: float = 90.0
    camera_yaw_deg: float = 0.0
    marker_size_mm: float = 45.0
    marker_family: str = "aruco_4x4_50"
    paper_xy_mm: List[float] = field(default_factory=lambda: [195.0, 15.0])
    paper_angle_deg: float = 25.0
    paper_size_mm: List[float] = field(default_factory=lambda: [148.0, 210.0])  # A5
    # Cyberwave's MuJoCo model of the SO-101 sits yawed against its twin
    # pose: with the twin at identity rotation and all joints at zero, the
    # sim arm reaches along world -y, while the URDF (ours and Cyberwave's)
    # reaches along +x. Measured with the overhead sim camera; joint signs
    # match. Set to 0 for a scene whose arm model follows the URDF.
    arm_base_yaw_deg: float = -90.0
    # Where the sim arm's base really sits, in the arm's own frame (mm,
    # x forward, y left), relative to the twin's reported position. Measured
    # by touching the jaw tip to the table at 3 targets with the wrist rolled
    # +/-80 deg (which cancels the jaw's own offset): the tip landed a
    # constant (-15, +20) mm away regardless of pan, so the base is there.
    arm_base_offset_mm: List[float] = field(default_factory=lambda: [-15.0, 20.0])
    state_file: str = "calibration/sim_scene.json"


CAMERA_PITCH_CANDIDATES = (90.0, -90.0, 0.0, 180.0)


# ---------------------------------------------------------------- frames


def quat_to_matrix(q: Dict[str, float]) -> np.ndarray:
    w, x, y, z = (float(q.get(k, d)) for k, d in (("w", 1.0), ("x", 0.0), ("y", 0.0), ("z", 0.0)))
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def rot_z(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def yaw_of(R: np.ndarray) -> float:
    return math.degrees(math.atan2(R[1, 0], R[0, 0]))


@dataclass
class TableFrame:
    """Table frame (mm) to Cyberwave world (m), from the arm twin's pose.

    ``urdf_from_table`` undoes the kinematics' forward-axis rotation, so a
    table point maps to the same place the FK puts the pen tip.
    ``R_world_arm`` is where the simulated arm's URDF base frame actually
    points: the twin's rotation times the sim model's own base yaw
    (``SimSceneConfig.arm_base_yaw_deg``).
    """

    origin_m: np.ndarray
    R_world_arm: np.ndarray
    urdf_from_table: np.ndarray

    def to_world(self, p_mm: Sequence[float]) -> np.ndarray:
        p = np.array([p_mm[0], p_mm[1], p_mm[2] if len(p_mm) > 2 else 0.0], float) / 1000.0
        return self.origin_m + self.R_world_arm @ (self.urdf_from_table @ p)

    def world_yaw(self, table_yaw_deg: float) -> float:
        R = self.R_world_arm @ self.urdf_from_table
        return yaw_of(R) + table_yaw_deg

    @classmethod
    def from_twin(cls, twin, kin, base_yaw_deg: float = 0.0, base_offset_mm: Sequence[float] = (0.0, 0.0)) -> "TableFrame":
        pos = twin._get_current_position()
        rot = twin._get_current_rotation()
        origin = np.array([pos.get("x", 0.0), pos.get("y", 0.0), pos.get("z", 0.0)], float)
        R = quat_to_matrix(rot) @ rot_z(base_yaw_deg)
        urdf_from_table = kin._urdf_forward.T
        off = np.array([base_offset_mm[0], base_offset_mm[1], 0.0]) / 1000.0
        return cls(origin + R @ (urdf_from_table @ off), R, urdf_from_table)


# ---------------------------------------------------------------- params


def fit_parameters(template: Dict[str, Any], wanted: Dict[str, Any]) -> Dict[str, Any]:
    """Map our parameter names onto the template's own keys.

    Templates are versioned server-side and their keys are not part of the
    SDK, so match by name: exact key first, then a key that contains ours.
    Unmatched values are dropped (and logged) rather than sent blind.
    """
    schema = template.get("parameters_schema") or template.get("parameter_schema") or {}
    keys = list((schema.get("properties") or {}).keys()) or list((template.get("defaults") or {}).keys())
    out: Dict[str, Any] = {}
    for name, value in wanted.items():
        aliases = name.split("|")
        hit = next((k for a in aliases for k in keys if k == a), None)
        hit = hit or next((k for a in aliases for k in keys if a in k), None)
        if hit is None:
            log.warning("template %s has no parameter like %r (has %s)", template.get("key"), name, keys)
            continue
        out[hit] = value
    return out


def _as_dict(obj) -> Dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    for attr in ("to_dict", "model_dump"):
        f = getattr(obj, attr, None)
        if f:
            return f()
    return dict(obj)


# ---------------------------------------------------------------- scene


class SimScene:
    def __init__(self, cw, environment_uuid: str, arm_twin, kin, cfg: SimSceneConfig, markers_mm: Dict[int, Sequence[float]]):
        self.cw = cw
        self.api = cw.api
        self.env = environment_uuid
        self.frame = TableFrame.from_twin(arm_twin, kin, cfg.arm_base_yaw_deg, cfg.arm_base_offset_mm)
        self.cfg = cfg
        self.markers_mm = {int(k): v for k, v in markers_mm.items()}
        self.state_path = Path(cfg.state_file)
        self.state: Dict[str, Any] = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}

    # -- bookkeeping
    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(self.state, indent=2))

    def template(self, key: str) -> Dict[str, Any]:
        ns, name = key.split("/", 1)
        t = self.api.src_app_api_procedural_primitives_get_namespaced_procedural_primitive_template(ns, name)
        return _as_dict(t)

    def _upsert_primitive(self, slot: str, template_key: str, name: str, params: Dict[str, Any], xyz_m, yaw_deg: float, extra: Optional[Dict[str, Any]] = None) -> str:
        from cyberwave.rest.models.environment_procedural_primitive_create_schema import EnvironmentProceduralPrimitiveCreateSchema
        from cyberwave.rest.models.environment_procedural_primitive_patch_schema import EnvironmentProceduralPrimitivePatchSchema
        from cyberwave.rest.models.position import Position
        from cyberwave.rest.models.rotation import Rotation

        half = math.radians(yaw_deg) / 2
        # The schemas' anyOf wrappers silently drop a plain dict (the
        # primitive then lands at the origin), so build them from JSON.
        rotation = Rotation.from_json(json.dumps({"w": math.cos(half), "x": 0.0, "y": 0.0, "z": math.sin(half)}))
        position = Position.from_json(json.dumps({"x": float(xyz_m[0]), "y": float(xyz_m[1]), "z": float(xyz_m[2])}))
        body = dict(name=name, parameters=params, position=position, rotation=rotation, fixed_base=True, **(extra or {}))
        pid = self.state.get(slot)
        if pid:
            try:
                self.api.src_app_api_environments_update_environment_procedural_primitive(
                    self.env, pid, EnvironmentProceduralPrimitivePatchSchema(**body)
                )
                log.info("moved %s", name)
                return pid
            except Exception as e:  # deleted in the dashboard: make a new one
                log.info("could not update %s (%s); creating it again", name, e)
        made = self.api.src_app_api_environments_create_environment_procedural_primitive(
            self.env, EnvironmentProceduralPrimitiveCreateSchema(template_key=template_key, **body)
        )
        made = _as_dict(made)
        for w in made.get("validation_warnings") or []:
            log.warning("%s: %s", name, w)
        self.state[slot] = made["id"]
        self._save()
        log.info("added %s", name)
        return made["id"]

    def add_markers(self) -> None:
        t = self.template(MARKER_TEMPLATE)
        size_m = self.cfg.marker_size_mm / 1000.0
        for mid, (x, y) in sorted(self.markers_mm.items()):
            params = fit_parameters(
                t,
                {
                    "family|dictionary": self.cfg.marker_family,
                    "marker_id|id": mid,
                    "size|marker_size": size_m,
                    "use_for_localization": True,
                    "disable_collision|visual|no_collision": True,
                },
            )
            xyz = self.frame.to_world((x, y, 1.0))
            self._upsert_primitive(f"marker_{mid}", MARKER_TEMPLATE, f"Sketch Butler marker {mid}", params, xyz, self.frame.world_yaw(0.0))

    def add_paper(self) -> None:
        t = self.template(PAPER_TEMPLATE)
        w, h = (v / 1000.0 for v in self.cfg.paper_size_mm)
        params = fit_parameters(t, {"width|size_x|length": w, "depth|size_y": h, "height|size_z|thickness": 0.001, "color": "#ffffff", "disable_collision|visual|no_collision": True})
        x, y = self.cfg.paper_xy_mm
        xyz = self.frame.to_world((x, y, 0.5))
        self._upsert_primitive(
            "paper", PAPER_TEMPLATE, "Sketch Butler paper", params, xyz, self.frame.world_yaw(self.cfg.paper_angle_deg),
            extra={"metadata": {"color": "#ffffff"}},
        )
        if self.state.get("paper"):
            self._paint_white(self.state["paper"])

    def _paint_white(self, pid: str) -> None:
        from cyberwave.rest.models.environment_procedural_primitive_patch_schema import EnvironmentProceduralPrimitivePatchSchema

        try:
            self.api.src_app_api_environments_update_environment_procedural_primitive(
                self.env, pid, EnvironmentProceduralPrimitivePatchSchema(color="#ffffff")
            )
        except Exception as e:
            log.warning("could not colour the paper white: %s", e)

    def add_camera(self, pitch_deg: Optional[float] = None):
        """Create (once) and aim the overhead camera twin. Returns the twin."""
        twin = None
        uid = self.state.get("camera_twin")
        if uid:
            try:
                twin = self.cw.twin(twin_id=uid)
            except Exception:
                twin = None
        if twin is None:
            existing = [t for t in self.cw.twins.list(environment_id=self.env) if getattr(t, "name", "") == CAMERA_NAME]
            if existing:
                twin = self.cw.twin(twin_id=existing[0].uuid)
            else:
                twin = self.cw.twin(CAMERA_ASSET, environment_id=self.env, name=CAMERA_NAME)
                log.info("added camera twin %s", twin.uuid)
            self.state["camera_twin"] = twin.uuid
            self._save()
        x, y = self.cfg.camera_xy_mm
        p = self.frame.to_world((x, y, self.cfg.camera_height_mm))
        twin.edit_position(x=float(p[0]), y=float(p[1]), z=float(p[2]))
        pitch = self.cfg.camera_pitch_deg if pitch_deg is None else pitch_deg
        twin.edit_rotation(yaw=self.frame.world_yaw(self.cfg.camera_yaw_deg), pitch=pitch, roll=0.0)
        self.state["camera_pitch_deg"] = pitch
        self._save()
        return twin

    def build(self):
        self.add_markers()
        self.add_paper()
        return self.add_camera(self.state.get("camera_pitch_deg"))


def grab_sim_frame(camera_twin, tries: int = 30, wait_s: float = 2.0):
    """Latest rendered frame from the camera twin in the running MuJoCo sim."""
    import time

    last = None
    for _ in range(tries):
        try:
            # capture_frame() is deprecated and forces source="local", which
            # the simulation runtime refuses: sim frames come from the cloud.
            frame = camera_twin.get_frame("numpy", source="cloud")
            if frame is not None:
                return frame
            last = "empty frame"
        except Exception as e:
            last = e
        time.sleep(wait_s)  # a fresh sim's camera stream takes a while to start
    raise RuntimeError(f"no frame from the sim camera: {last}")
