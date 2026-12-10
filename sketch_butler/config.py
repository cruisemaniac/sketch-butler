"""Settings, loaded from a YAML file (see ``config.example.yaml``).

Every field has a default that works in simulation, so the code runs
before the arm arrives. Values you measure on the real setup (pen-down
height, homography, correction table) go into the YAML file.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class ArmConfig:
    backend: str = "cyberwave"  # "cyberwave" (playground, MuJoCo or the real arm) or "sim" (offline, for tests)
    cyberwave_mode: str = "playground"  # playground (browser sim) | simulation (MuJoCo, uses credits) | live (real arm)
    asset: str = "the-robot-studio/so101"
    twin_id: Optional[str] = None
    environment_id: Optional[str] = None
    # Cyberwave twin joint name for each URDF joint. The SO-101 twin reports
    # its joints as "_1".."_6" over the SDK (the dashboard shows 1..6).
    joint_names: Dict[str, str] = field(
        default_factory=lambda: {
            "shoulder_pan": "_1",
            "shoulder_lift": "_2",
            "elbow_flex": "_3",
            "wrist_flex": "_4",
            "wrist_roll": "_5",
            "gripper": "_6",
        }
    )
    # Per-joint sign and offset between URDF zero and the twin's zero,
    # in case the calibrated arm disagrees with the URDF.
    joint_sign: Dict[str, float] = field(default_factory=dict)
    joint_offset_rad: Dict[str, float] = field(default_factory=dict)
    gripper_open_rad: float = 1.2
    gripper_closed_rad: float = 0.0
    gripper_pen_rad: float = 0.15  # closed on a thick marker
    # Tool up high (about x 175, z 220 mm) and clear of the paper.
    home_joints: Dict[str, float] = field(
        default_factory=lambda: {
            "shoulder_pan": 0.0,
            "shoulder_lift": -1.1,
            "elbow_flex": 0.1,
            "wrist_flex": 1.55,
            "wrist_roll": 0.0,
        }
    )
    command_rate_hz: float = 30.0


@dataclass
class SafetyConfig:
    max_joint_speed_rad_s: float = 1.0
    slow_zone_speed_rad_s: float = 0.35
    max_step_rad: float = 0.05
    # Table-frame workspace box in mm; nothing outside it is commanded.
    workspace_min_mm: List[float] = field(default_factory=lambda: [60.0, -220.0, -2.0])
    workspace_max_mm: List[float] = field(default_factory=lambda: [340.0, 220.0, 300.0])
    min_tool_z_mm: float = -2.0  # pen may press 2 mm "into" the paper
    hand_slow_radius_mm: float = 120.0


@dataclass
class DrawConfig:
    # Paper square centre and size in the table frame (mm).
    paper_center_mm: List[float] = field(default_factory=lambda: [190.0, 0.0])
    drawing_size_mm: float = 120.0
    pen_offset_mm: float = 40.0  # pen tip beyond the gripper frame
    z_down_mm: float = 0.0  # calibrated pen-down height
    z_up_mm: float = 15.0
    z_travel_mm: float = 30.0  # straight-down pen reach ends near 80 mm up
    waypoint_step_mm: float = 2.5
    draw_speed_mm_s: float = 25.0
    travel_speed_mm_s: float = 80.0
    target_strokes: List[int] = field(default_factory=lambda: [150, 400])
    style: str = "stipple"  # stipple | dotted | lines
    dots: int = 1800  # total stipple dots across all pens
    dot_lift_mm: float = 4.0  # pen-up height between nearby dots
    dot_spacing_mm: float = 1.6  # for "dotted" lines
    dot_dwell_s: float = 0.08
    # Paper may sit anywhere. "auto" finds it with the overhead camera;
    # "fixed" uses paper_center_mm and paper_angle_deg.
    paper_mode: str = "auto"
    paper_angle_deg: float = 0.0  # direction of the picture's top, 180 = toward the arm
    paper_margin_mm: float = 12.0
    min_drawing_mm: float = 60.0
    # Colour dots ("cmyk" style): grid spacing and which marker colours to use.
    cmyk_pitch_mm: float = 2.6
    cmyk_inks: List[str] = field(default_factory=lambda: ["yellow", "cyan", "magenta", "black"])


@dataclass
class PenSlot:
    name: str = "black"
    rgb: List[int] = field(default_factory=lambda: [20, 20, 20])


@dataclass
class RackConfig:
    """Where the pen waits when it is not drawing.

    For now this is one pen standing upright, tip down, in a hole in any
    block (a drilled scrap of wood works). Pens stand upright, tip down, in holes on an arc centred on the arm's
    base axis, because the SO-101 can point straight down only within a
    ring around its base. Slot i sits at angle
    ``start_deg + i * pitch_deg`` and ``radius_mm`` from the base axis.
    """

    radius_mm: float = 165.0
    start_deg: float = -50.0  # 0 = straight ahead, negative = arm's right
    pitch_deg: float = -9.0
    tip_z_mm: float = 12.0  # height of a resting pen tip (hole floor)
    approach_mm: float = 25.0
    # One pen for now. Multi-colour swaps are a later step: add slots here.
    pens: List[PenSlot] = field(default_factory=lambda: [PenSlot("black", [20, 20, 20])])
    marker_id: Optional[int] = 10  # ArUco on the rack lid, used to check its pose


@dataclass
class CameraConfig:
    overhead_source: Any = 1  # OpenCV index, file path, or "cyberwave:<sensor_id>"
    front_source: Any = 0
    homography_file: str = "calibration/homography.npy"
    correction_file: str = "calibration/correction.json"
    # ArUco marker ids and their centres in the table frame (mm).
    aruco_dict: str = "DICT_4X4_50"
    aruco_markers_mm: Dict[int, List[float]] = field(
        default_factory=lambda: {
            0: [100.0, 150.0],
            1: [300.0, 150.0],
            2: [300.0, -150.0],
            3: [100.0, -150.0],
        }
    )


@dataclass
class FetchConfig:
    grasp_z_mm: float = 8.0
    lift_mm: float = 100.0
    handover_zone_mm: List[float] = field(default_factory=lambda: [120.0, 130.0, 260.0, 220.0])  # xmin,ymin,xmax,ymax
    handover_height_mm: float = 30.0
    tray_mm: List[float] = field(default_factory=lambda: [150.0, -170.0])
    palm_wait_s: float = 10.0
    # Wrist roll = object angle on the table - pan angle, times sign, plus offset.
    roll_sign: float = 1.0
    roll_offset_rad: float = 0.0
    vlm_model: str = "gemini-robotics-er-2-preview"


@dataclass
class AgentConfig:
    model: str = "claude-opus-5-5"
    effort: str = "low"  # voice needs fast replies
    wake_word: str = "butler"
    stt: str = "typed"  # typed | whisper
    tts: str = "print"  # print | say | pyttsx3
    whisper_model: str = "base.en"


def _sim_scene_cfg():
    from .sim_scene import SimSceneConfig

    return SimSceneConfig()


@dataclass
class Config:
    arm: ArmConfig = field(default_factory=ArmConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    draw: DrawConfig = field(default_factory=DrawConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    fetch: FetchConfig = field(default_factory=FetchConfig)
    rack: RackConfig = field(default_factory=RackConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    sim_scene: "SimSceneConfig" = field(default_factory=lambda: _sim_scene_cfg())
    output_dir: str = "runs"


def _merge(dc: Any, data: Dict[str, Any]) -> Any:
    kwargs = {}
    for f in dataclasses.fields(dc):
        if f.name not in data:
            continue
        current = getattr(dc, f.name)
        value = data[f.name]
        if dataclasses.is_dataclass(current) and isinstance(value, dict):
            kwargs[f.name] = _merge(current, value)
        else:
            kwargs[f.name] = value
    unknown = set(data) - {f.name for f in dataclasses.fields(dc)}
    if unknown:
        raise ValueError(f"unknown config keys in {type(dc).__name__}: {sorted(unknown)}")
    return dataclasses.replace(dc, **kwargs)


def load_config(path: Optional[str | Path] = None) -> Config:
    cfg = Config()
    if path is None:
        default = Path("config.yaml")
        if not default.exists():
            return cfg
        path = default
    data = yaml.safe_load(Path(path).read_text()) or {}
    cfg = _merge(cfg, data)
    # YAML keys for marker ids arrive as ints already; normalise anyway.
    cfg.camera.aruco_markers_mm = {int(k): v for k, v in cfg.camera.aruco_markers_mm.items()}
    cfg.rack.pens = [p if isinstance(p, PenSlot) else PenSlot(**p) for p in cfg.rack.pens]
    return cfg
