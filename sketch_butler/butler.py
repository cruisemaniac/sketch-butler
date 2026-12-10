"""The Butler: shared core (arm, cameras, calibration) plus the skills.

Skills are plain methods so the agent, the CLI and the tests all call the
same code. Each one plans and validates its whole motion before the arm
moves, and returns a short text result that the agent can read out.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from . import strokes as st
from .arm import make_backend
from .calibration import CorrectionTable, pixels_to_table
from .config import Config
from .kinematics import ARM_JOINTS, DOWN, SO101Kinematics
from .lineart import photo_to_strokes
from .motion import CartesianMover
from .safety import EmergencyStop, SafeArm, UnsafeTarget

log = logging.getLogger(__name__)

Progress = Callable[[str], None]


def _noop(_: str) -> None:
    pass


@dataclass
class SketchPlan:
    strokes01: List[np.ndarray]
    dots01: List[np.ndarray]
    placement: object
    segments: List[Tuple[str, List[np.ndarray], float]]  # (move|path|dwell, joints, dt)
    stats: dict
    out_dir: Path


def _slug(text: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "drawing"


class Butler:
    def __init__(self, cfg: Config, backend=None, realtime: bool = False):
        self.cfg = cfg
        self.backend = backend or make_backend(cfg.arm, realtime=realtime)
        self.kin = SO101Kinematics(tool_offset_mm=0.0)
        self.arm = SafeArm(self.backend, self.kin, cfg.arm, cfg.safety, hand_position_mm=self._hand_mm)
        self.correction = CorrectionTable.load(cfg.camera.correction_file)
        self.mover = CartesianMover(self.arm, self.correction)
        self.holding_pen = False
        self.holding: Optional[str] = None
        self._hand: Optional[np.ndarray] = None
        self._overhead = None
        self._front = None
        self._pointer = None
        self._palm = None
        self._H = None
        self.lock = threading.Lock()  # one skill at a time

    # ------------------------------------------------------------ core
    def _hand_mm(self):
        return self._hand

    def set_tool(self, offset_mm: float) -> None:
        self.kin.tool_offset_mm = offset_mm

    @property
    def H(self) -> np.ndarray:
        if self._H is None:
            path = Path(self.cfg.camera.homography_file)
            if not path.exists():
                raise RuntimeError(f"no homography at {path}; run `butler calibrate-camera` first")
            self._H = np.load(path)
        return self._H

    def overhead(self):
        if self._overhead is None:
            from .vision import Camera

            self._overhead = Camera(self.cfg.camera.overhead_source, self._camera_twin(self.cfg.camera.overhead_source))
        return self._overhead

    def front(self):
        if self._front is None:
            from .vision import Camera

            self._front = Camera(self.cfg.camera.front_source, self._camera_twin(self.cfg.camera.front_source))
        return self._front

    def _camera_twin(self, source):
        """The arm twin for "cyberwave:" sources, the named camera twin for "cwtwin:"."""
        if isinstance(source, str) and source.startswith("cwtwin:"):
            cw = getattr(self.backend, "cw", None)
            if cw is None:
                raise RuntimeError("cwtwin: cameras need the cyberwave arm backend")
            ref = source.split(":", 1)[1]
            if ref.count("-") == 4:
                return cw.twin(twin_id=ref)
            env = getattr(self.backend, "environment_uuid", None)
            for t in cw.twins.list(environment_id=env):
                if getattr(t, "name", "") == ref:
                    return cw.twin(twin_id=t.uuid)
            raise RuntimeError(f"no camera twin named {ref!r}; run `butler sim-setup`")
        return getattr(self.backend, "twin", None)

    def out_dir(self, name: str) -> Path:
        d = Path(self.cfg.output_dir) / f"{time.strftime('%Y%m%d-%H%M%S')}-{name}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def stop(self) -> str:
        self.arm.stop()
        return "Stopped."

    def home(self) -> str:
        self.arm.home()
        return "Home."

    def open_gripper(self) -> None:
        self.arm.gripper(self.cfg.arm.gripper_open_rad)

    # ------------------------------------------------------- pen pick
    def pen_slot_xy(self, slot: int = 0) -> np.ndarray:
        r = self.cfg.rack
        ang = math.radians(r.start_deg + slot * r.pitch_deg)
        return np.array([r.radius_mm * math.cos(ang), r.radius_mm * math.sin(ang)])

    def _pen_heights(self) -> Tuple[float, float]:
        r = self.cfg.rack
        grasp = r.tip_z_mm + self.cfg.draw.pen_offset_mm
        return grasp, grasp + r.approach_mm

    def pick_pen(self, slot: int = 0) -> str:
        """Scripted pick of a pen standing upright in its holder."""
        if self.holding_pen:
            return "Already holding the pen."
        x, y = self.pen_slot_xy(slot)
        grasp_z, above_z = self._pen_heights()
        self.set_tool(0.0)
        self.open_gripper()
        self.mover.move_to((x, y, above_z))
        self.mover.line_to((x, y, grasp_z), speed_mm_s=20)
        self.arm.gripper(self.cfg.arm.gripper_pen_rad)
        self.mover.line_to((x, y, above_z), speed_mm_s=20)
        self.holding_pen = True
        self.pen_slot = slot
        self.set_tool(self.cfg.draw.pen_offset_mm)
        return f"Got the {self.cfg.rack.pens[slot].name} pen."

    def return_pen(self) -> str:
        if not self.holding_pen:
            return "Not holding a pen."
        x, y = self.pen_slot_xy(getattr(self, "pen_slot", 0))
        grasp_z, above_z = self._pen_heights()
        self.set_tool(0.0)
        self.mover.move_to((x, y, above_z))
        self.mover.line_to((x, y, grasp_z + 1.0), speed_mm_s=15)
        self.open_gripper()
        self.mover.line_to((x, y, above_z), speed_mm_s=20)
        self.holding_pen = False
        return "Pen is back in its holder."

    # ----------------------------------------------------------- paper
    def reach(self):
        from .paper import measure_reach

        if getattr(self, "_reach", None) is None:
            d = self.cfg.draw
            kin = SO101Kinematics(tool_offset_mm=d.pen_offset_mm)
            self._reach = measure_reach(kin, d.z_down_mm, d.z_up_mm)
        return self._reach

    def find_placement(self, frame=None):
        """Where to draw: find the paper (auto) or use the fixed spot."""
        from .paper import find_paper, fit_drawing, fixed_placement

        d = self.cfg.draw
        if d.paper_mode == "fixed":
            return fixed_placement(d.paper_center_mm, d.paper_angle_deg, d.drawing_size_mm), None
        if frame is None:
            frame = self.overhead().read()
        paper = find_paper(frame, self.H)
        if paper is None:
            raise LookupError("I can't see any paper on the table.")
        pl = fit_drawing(paper, self.reach(), d.paper_margin_mm, d.drawing_size_mm, d.min_drawing_mm)
        return pl, paper

    # ---------------------------------------------------------- sketch
    def take_photo(self, out_dir: Path) -> Path:
        import cv2

        frame = self.front().read()
        path = out_dir / "photo.jpg"
        cv2.imwrite(str(path), frame)
        return path

    def plan_sketch(
        self,
        photo=None,
        pattern: Optional[str] = None,
        style: Optional[str] = None,
        placement=None,
        overhead_frame=None,
        sign: bool = True,
        subject: Optional[str] = None,
        draw_client=None,
    ) -> SketchPlan:
        """Everything up to (not including) motion. Fails before the arm moves."""
        import cv2

        from .stipple import StippleParams, dotted_from_strokes, photo_to_dots, render_dots

        d = self.cfg.draw
        style = style or d.style
        if subject and style == "stipple":
            style = "dotted"  # a line drawing has no tones to stipple
        name = pattern or (f"draw-{_slug(subject)}" if subject else f"sketch-{style}")
        out = self.out_dir(name)
        if placement is None:
            placement, _ = self.find_placement(overhead_frame)

        # 1. picture -> strokes and/or dots in 0..1 units
        strokes01: List[np.ndarray] = []
        dots01: List[np.ndarray] = []
        ink_colors = None
        inks: List[str] = []
        if style == "cmyk" and not (pattern or subject):
            from .cmyk import CmykParams, photo_to_cmyk_dots

            if photo is None:
                photo = self.take_photo(out)
            pitch = d.cmyk_pitch_mm / placement.size_mm
            dots01, inks, ink_colors = photo_to_cmyk_dots(photo, CmykParams(pitch=pitch, inks=d.cmyk_inks))
        elif pattern or subject:
            if subject:
                from .generate import draw_subject

                strokes01 = draw_subject(subject, model=self.cfg.agent.model, client=draw_client)
            else:
                strokes01 = st.test_pattern(pattern)
            if style != "lines":
                dots01 = [dotted_from_strokes(strokes01, d.dot_spacing_mm / placement.size_mm)]
                strokes01 = []
        else:
            if photo is None:
                photo = self.take_photo(out)
            if style == "stipple":
                dots01, dens = photo_to_dots(photo, StippleParams(dots=d.dots))
                cv2.imwrite(str(out / "density.png"), ((1 - dens) * 255).astype(np.uint8))
            else:
                strokes01, mask = photo_to_strokes(photo, None, tuple(d.target_strokes))
                cv2.imwrite(str(out / "ink.png"), (~mask).astype(np.uint8) * 255)
                if style == "dotted":
                    dots01 = [dotted_from_strokes(strokes01, d.dot_spacing_mm / placement.size_mm)]
                    strokes01 = []
        if sign:
            strokes01 = strokes01 + signature_strokes()

        # 2. previews
        st.save_svg(strokes01, out / "drawing.svg")
        preview = render_dots(dots01, str(out / "preview.png"), colors=ink_colors) if dots01 else np.full((800, 800, 3), 255, np.uint8)
        for s in strokes01:
            pts = np.round(np.asarray(s) * 800).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(preview, [pts], False, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.imwrite(str(out / "preview.png"), preview)

        # 3. onto the paper, then IK for every waypoint: no validation, no motion
        paper_strokes = [placement.map(s) for s in strokes01]
        paper_dots = [placement.map(np.asarray(L)) for L in dots01 if len(L)]
        kin_pen = SO101Kinematics(tool_offset_mm=d.pen_offset_mm)
        planner = CartesianMover(
            SafeArm(_NullBackend(self.arm.joints), kin_pen, self.cfg.arm, self.cfg.safety), self.correction
        )
        segments, seed, last = self._plan_dots(planner, paper_dots, self.arm._q)
        moves = st.plan_pen_moves(paper_strokes, d)
        segs2, seed = self._plan_strokes(planner, moves, seed, last)
        segments += segs2

        stats = st.stats(paper_strokes, d) if paper_strokes else {"strokes": 0, "draw_mm": 0, "travel_mm": 0, "est_minutes": 0.0}
        n_dots = int(sum(len(x) for x in paper_dots))
        stats["dots"] = n_dots
        stats["style"] = style
        if inks:
            stats["inks"] = ", ".join(f"{n} {len(L)}" for n, L in zip(inks, dots01))
        stats["placement"] = placement.describe()
        stats["est_minutes"] = round(stats["est_minutes"] + n_dots * self._seconds_per_dot() / 60, 1)
        stats["waypoints"] = int(sum(len(p) for _, p, _ in segments))
        (out / "plan.txt").write_text("\n".join(f"{k}: {v}" for k, v in stats.items()) + "\n")
        log.info("sketch plan %s -> %s", stats, out)
        return SketchPlan(strokes01, dots01, placement, segments, stats, out)

    def _seconds_per_dot(self) -> float:
        d = self.cfg.draw
        return 2 * (d.dot_lift_mm + 1) / d.draw_speed_mm_s + d.dot_dwell_s + 0.15

    def _plan_dots(self, planner, layers, seed):
        """Per dot: hover, touch down, dwell, lift. Long hops go up higher."""
        d = self.cfg.draw
        segs: List[Tuple[str, List[np.ndarray], float]] = []
        last = None
        for dots in layers:
            for x, y in dots:
                hop = None if last is None else float(np.hypot(x - last[0], y - last[1]))
                hover_z = d.z_down_mm + d.dot_lift_mm if (hop is not None and hop < 12.0) else d.z_up_mm
                q_hover = planner.solve((x, y, hover_z), seed=seed)
                q_down = planner.solve((x, y, d.z_down_mm), seed=q_hover)
                if hop is None or hop >= 12.0:
                    segs.append(("move", [q_hover], 0.0))
                else:
                    segs.append(("path", [q_hover], 0.05))
                segs.append(("path", [q_down], (hover_z - d.z_down_mm) / d.draw_speed_mm_s))
                segs.append(("dwell", [q_down], d.dot_dwell_s))
                segs.append(("path", [q_hover], (hover_z - d.z_down_mm) / d.draw_speed_mm_s))
                seed, last = q_hover, (x, y)
        return segs, seed, last

    def _plan_strokes(self, planner, moves, seed, last):
        d = self.cfg.draw
        segs: List[Tuple[str, List[np.ndarray], float]] = []
        for mv in moves:
            if mv.kind == "travel":
                p = mv.points[0]
                if last is None:
                    q = planner.solve(p, seed=seed)
                    segs.append(("move", [q], 0.0))
                    seed = q
                else:
                    # straight pen-up hop, so the pen never dips on the way
                    hop = st.resample(np.array([last[:2], p[:2]]), 5.0)
                    hop3 = np.column_stack([hop, np.full(len(hop), d.z_up_mm)])[1:]
                    if len(hop3):
                        path = planner.plan_polyline(hop3, seed=seed)
                        segs.append(("path", path, 5.0 / d.travel_speed_mm_s))
                        seed = path[-1]
            else:
                path = planner.plan_polyline(mv.points, seed=seed)
                segs.append(("path", path, d.waypoint_step_mm / d.draw_speed_mm_s))
                seed = path[-1]
                last = mv.points[-1]
        return segs, seed

    def draw_plan(self, plan: SketchPlan, progress: Progress = _noop) -> str:
        d = self.cfg.draw
        if not self.holding_pen and self.cfg.arm.backend != "sim":
            raise UnsafeTarget("pick up the pen first")
        self.set_tool(d.pen_offset_mm)
        n = len(plan.segments)
        said = set()
        for i, (kind, path, dt) in enumerate(plan.segments):
            if kind == "move":
                self.arm.move_joints(path[0], speed_scale=0.8)
            elif kind == "dwell":
                self.arm._sleep(dt)
            else:
                self.arm.stream_joints(path, dt=max(dt, 1.0 / self.cfg.arm.command_rate_hz))
            pct = int(100 * (i + 1) / n)
            for mark in (25, 50, 75):
                if pct >= mark and mark not in said:
                    said.add(mark)
                    progress(f"{mark}% drawn")
        # lift clear of the paper
        here = self.arm.tool_position()
        self.mover.line_to((here[0], here[1], d.z_up_mm), speed_mm_s=d.draw_speed_mm_s)
        dots = plan.stats.get("dots", 0)
        what = f"{dots} dots" if dots else f"{plan.stats['strokes']} strokes"
        return f"Done: {what}, about {plan.stats['est_minutes']} minutes."

    def sketch(self, photo=None, pattern: Optional[str] = None, style: Optional[str] = None, progress: Progress = _noop, hand_pen_back: bool = False, subject: Optional[str] = None) -> str:
        """The full "draw me": photo (or "draw a cat"), find paper, plan, pick pen, draw, put the pen away."""
        if subject:
            progress(f"Sketching {subject} first...")
        plan = self.plan_sketch(photo=photo, pattern=pattern, style=style, subject=subject)
        progress(f"Planned {plan.stats['placement']}: about {plan.stats['est_minutes']} minutes.")
        if self.cfg.arm.backend != "sim":
            self.pick_pen()
        try:
            result = self.draw_plan(plan, progress)
        finally:
            if self.cfg.arm.backend != "sim" and self.holding_pen and not self.arm.stop_event.is_set():
                if hand_pen_back:
                    self.handover(item="pen")
                else:
                    self.return_pen()
        self.home()
        return result + f" Preview saved in {plan.out_dir}."

    # ------------------------------------------------------------ fetch
    def locate(self, query: str) -> Tuple[np.ndarray, float, np.ndarray]:
        """Find ``query`` with the VLM. Returns (table xy mm, table angle, frame)."""
        from .vision import GeminiPointer, grasp_angle

        if self._pointer is None:
            self._pointer = GeminiPointer(self.cfg.fetch.vlm_model)
        frame = self.overhead().read()
        hit = self._pointer.point(frame, query)
        if hit is None:
            raise LookupError(f"I can't see the {query}.")
        xy = pixels_to_table(self.H, np.array([hit.uv]))[0]
        ang_img = grasp_angle(frame, hit.uv)
        # map the object's axis into the table frame through the homography
        ax = np.array([[hit.uv[0], hit.uv[1]], [hit.uv[0] + 30 * math.cos(ang_img), hit.uv[1] + 30 * math.sin(ang_img)]])
        a, b = pixels_to_table(self.H, ax)
        ang = math.atan2(b[1] - a[1], b[0] - a[0])
        return xy, ang, frame

    def wrist_roll_for(self, xy: Sequence[float], table_angle: float) -> float:
        """Roll so the jaws close across an object lying at ``table_angle``."""
        f = self.cfg.fetch
        pan = math.atan2(xy[1], xy[0])
        roll = f.roll_sign * (table_angle - pan + math.pi / 2) + f.roll_offset_rad
        roll = (roll + math.pi / 2) % math.pi - math.pi / 2  # jaws are symmetric
        return roll

    def pick_at(self, xy: Sequence[float], table_angle: float = 0.0) -> None:
        f = self.cfg.fetch
        self.set_tool(0.0)
        above = (xy[0], xy[1], f.grasp_z_mm + f.lift_mm)
        q = self.mover.solve(above)
        q[4] = self.wrist_roll_for(xy, table_angle)
        self.open_gripper()
        self.arm.move_joints(q)
        self.mover.line_to((xy[0], xy[1], f.grasp_z_mm), speed_mm_s=30)
        self.arm.gripper(self.cfg.arm.gripper_closed_rad)
        self.mover.line_to(above, speed_mm_s=40)

    def fetch(self, item: str, progress: Progress = _noop) -> str:
        """Find, pick, and hand over ``item`` (tray if no palm shows up)."""
        if self.holding_pen:
            self.return_pen()
        xy, ang, _ = self.locate(item)
        progress(f"Found the {item} at x {xy[0]:.0f}, y {xy[1]:.0f} mm.")
        self.pick_at(xy, ang)
        self.holding = item
        return self.handover(item)

    def place_in_tray(self) -> str:
        f = self.cfg.fetch
        x, y = f.tray_mm
        self.set_tool(0.0)
        self.mover.move_to((x, y, f.grasp_z_mm + f.lift_mm))
        self.mover.line_to((x, y, f.grasp_z_mm + 20), speed_mm_s=30)
        self.open_gripper()
        self.mover.line_to((x, y, f.grasp_z_mm + f.lift_mm), speed_mm_s=40)
        return "Left it in the tray."

    def wait_for_palm(self, timeout_s: float) -> Optional[np.ndarray]:
        from .vision import PalmDetector

        if self._palm is None:
            self._palm = PalmDetector()
        zone = self.cfg.fetch.handover_zone_mm
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if self.arm.stop_event.is_set():
                raise EmergencyStop("stopped")
            frame = self.overhead().read()
            uv = self._palm.find_open_palm(frame)
            if uv is not None:
                xy = pixels_to_table(self.H, np.array([uv]))[0]
                if zone[0] <= xy[0] <= zone[2] and zone[1] <= xy[1] <= zone[3]:
                    return xy
        return None

    def handover(self, item: str = "it") -> str:
        """Put the held item into an open palm in the handover zone."""
        f = self.cfg.fetch
        palm = self.wait_for_palm(f.palm_wait_s)
        if palm is None:
            if self.holding_pen:
                return self.return_pen()
            result = self.place_in_tray()
            self.holding = None
            self.home()
            return f"No hand showed up, so the {item} is in the tray."
        self._hand = palm
        try:
            self.set_tool(self.cfg.draw.pen_offset_mm if self.holding_pen else 0.0)
            above = (palm[0], palm[1], f.handover_height_mm + 80)
            self.mover.move_to(above, speed_scale=0.5)  # slow zone applies too
            self.mover.line_to((palm[0], palm[1], f.handover_height_mm), speed_mm_s=20)
            self.open_gripper()
            time.sleep(0.5)
            self.mover.line_to(above, speed_mm_s=30)
        finally:
            self._hand = None
        self.holding = None
        self.holding_pen = False
        self.set_tool(0.0)
        self.home()
        return f"Here's the {item}."


class _NullBackend:
    """Backend used only for planning: holds a joint state, moves nothing."""

    def __init__(self, joints):
        self._j = dict(joints)

    def read_joints(self):
        return dict(self._j)

    def send_joints(self, joints):
        raise RuntimeError("planner backend cannot move")

    def set_gripper(self, angle):
        raise RuntimeError("planner backend cannot move")


def signature_strokes() -> List[np.ndarray]:
    """A small looping scribble in the bottom-right corner (0..1 units)."""
    t = np.linspace(0, 3 * np.pi, 60)
    x = 0.80 + 0.12 * t / t[-1] + 0.012 * np.sin(2 * t)
    y = 0.93 - 0.02 * np.sin(t) * np.cos(0.5 * t)
    return [np.stack([x, y], axis=1)]
