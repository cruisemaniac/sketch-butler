"""Command line: ``butler <command>``. Run ``butler -h`` for the list."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from .config import load_config


def _butler(args, realtime=False, backend=None):
    from .butler import Butler

    cfg = load_config(args.config)
    if getattr(args, "backend", None):
        cfg.arm.backend = args.backend
    if backend:
        cfg.arm.backend = backend
    if getattr(args, "mode", None):
        cfg.arm.cyberwave_mode = args.mode
    return Butler(cfg, realtime=realtime)


def cmd_reach(args):
    from .kinematics import SO101Kinematics

    cfg = load_config(args.config)
    for z in (cfg.draw.z_down_mm, cfg.draw.z_up_mm):
        k = SO101Kinematics(tool_offset_mm=cfg.draw.pen_offset_mm)
        xs = np.arange(80, 341, 20)
        ys = np.arange(-200, 201, 20)
        m = k.reach_map(xs, ys, z)
        print(f"\npen tip straight down at z = {z} mm (pen offset {cfg.draw.pen_offset_mm} mm); x across, y down")
        print("      " + "".join(f"{x:5d}" for x in xs))
        for y, row in zip(ys, m):
            print(f"{y:5d} " + "".join("    #" if v else "    ." for v in row))


def cmd_markers(args):
    from .calibration import make_marker_sheet

    cfg = load_config(args.config)
    make_marker_sheet(args.out, sorted(cfg.camera.aruco_markers_mm), dict_name=cfg.camera.aruco_dict)
    print(f"wrote {args.out}: print it, cut the markers out, tape their centres at:")
    for i, xy in sorted(cfg.camera.aruco_markers_mm.items()):
        print(f"  id {i}: x {xy[0]:.0f} mm, y {xy[1]:.0f} mm (from the base axis; x forward, y left)")


def cmd_calibrate_camera(args):
    import cv2

    from .calibration import compute_homography
    from .vision import Camera

    cfg = load_config(args.config)
    frame = cv2.imread(args.image) if args.image else _butler(args).overhead().read()
    H, err = compute_homography(frame, cfg.camera.aruco_markers_mm, cfg.camera.aruco_dict)
    out = Path(cfg.camera.homography_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, H)
    print(f"saved {out}; marker reprojection error {err:.2f} mm")


def cmd_grid_test(args):
    """Touch a 3 x 3 grid, then type where each dot landed (measured with a ruler)."""
    from .calibration import CorrectionTable, grid_targets

    b = _butler(args, realtime=True)
    d = b.cfg.draw
    targets = grid_targets(d.paper_center_mm, d.drawing_size_mm * 0.8)
    if b.cfg.arm.backend != "sim":
        print(b.pick_pen())
    b.set_tool(d.pen_offset_mm)
    b.mover.correction = None  # measure the raw arm
    for x, y in targets:
        b.mover.move_to((x, y, d.z_up_mm))
        b.mover.line_to((x, y, d.z_down_mm), speed_mm_s=10)
        b.mover.line_to((x, y, d.z_up_mm), speed_mm_s=10)
    b.home()
    if args.no_input:
        return
    measured = []
    for x, y in targets:
        raw = input(f"dot aimed at ({x:.0f}, {y:.0f}) landed at x,y mm [enter = spot on]: ").strip()
        measured.append([float(v) for v in raw.split(",")] if raw else [x, y])
    table = CorrectionTable(np.array(targets), np.array(measured))
    table.save(b.cfg.camera.correction_file)
    print(f"mean error {table.mean_error_mm():.2f} mm; saved {b.cfg.camera.correction_file}")


def cmd_find_paper(args):
    import cv2

    from .calibration import table_to_pixels

    b = _butler(args)
    frame = cv2.imread(args.image) if args.image else b.overhead().read()
    pl, paper = b.find_placement(frame)
    print(pl.describe())
    if paper is not None:
        vis = frame.copy()
        cv2.polylines(vis, [table_to_pixels(b.H, paper.corners_mm).astype(np.int32)], True, (0, 200, 0), 2)
        cv2.polylines(vis, [table_to_pixels(b.H, pl.corners()).astype(np.int32)], True, (0, 0, 255), 2)
        top = table_to_pixels(b.H, np.array([pl.center, pl.center + pl.up * pl.size_mm / 2]))
        cv2.arrowedLine(vis, tuple(map(int, top[0])), tuple(map(int, top[1])), (255, 0, 0), 2)
        cv2.imwrite(args.out, vis)
        print(f"wrote {args.out} (green = paper, red = drawing area, blue = picture top)")


def cmd_preview(args):
    from .paper import fixed_placement

    b = _butler(args, backend="sim")
    d = b.cfg.draw
    pl = fixed_placement(d.paper_center_mm, d.paper_angle_deg, d.drawing_size_mm)
    plan = b.plan_sketch(photo=args.photo, pattern=args.pattern, subject=args.subject, style=args.style, placement=pl)
    print(plan.stats)
    print(f"preview: {plan.out_dir / 'preview.png'}")


def cmd_draw(args):
    b = _butler(args, realtime=True)
    try:
        print(b.sketch(photo=args.photo, pattern=args.pattern, subject=args.subject, style=args.style, progress=print))
    except KeyboardInterrupt:
        b.stop()
        print("stopped")


def cmd_fetch(args):
    b = _butler(args, realtime=True)
    try:
        print(b.fetch(args.item, progress=print))
    except KeyboardInterrupt:
        b.stop()


def cmd_home(args):
    b = _butler(args, realtime=True)
    print(b.home())


def cmd_sim_demo(args):
    """Offline end to end: fake overhead image, calibrate, find paper, plan, draw, plot."""
    import cv2

    from .calibration import compute_homography
    from .simscene import render
    from .simplot import plot_pen_path

    b = _butler(args, backend="sim")
    cam = b.cfg.camera
    img, _ = render(cam.aruco_markers_mm, paper_center_mm=args.paper_xy, paper_angle_deg=args.paper_angle)
    H, err = compute_homography(img, cam.aruco_markers_mm, cam.aruco_dict)
    b._H = H
    print(f"homography error {err:.2f} mm")
    plan = b.plan_sketch(photo=args.photo, pattern=args.pattern, subject=args.subject, style=args.style, overhead_frame=img)
    print(plan.stats)
    print(b.draw_plan(plan))
    cv2.imwrite(str(plan.out_dir / "overhead.png"), img)
    out = plot_pen_path(b, plan, img, H, plan.out_dir / "sim_result.png")
    print(f"simulated drawing: {out}")


def cmd_cw_check(args):
    """Connect to the Cyberwave twin, read joints, wiggle the pan joint, and
    ask Cyberwave's own planner (set_pose, plan only) for a Cartesian pose."""
    import time

    from .arm import CyberwaveArm
    from .kinematics import ARM_JOINTS, SO101Kinematics

    cfg = load_config(args.config)
    if args.mode:
        cfg.arm.cyberwave_mode = args.mode
    arm = CyberwaveArm(cfg.arm)
    joints = arm.read_joints()
    print("twin joints (URDF names, rad):", {k: round(v, 3) for k, v in joints.items()})
    missing = [n for n in ARM_JOINTS if n not in joints]
    if missing:
        print("joint names not matched, set arm.joint_names in config.yaml:", missing)
        print("raw twin joints:", dict(arm.twin.get_joints()))
        return
    q = dict(joints)
    for delta in (0.15, -0.15, 0.0):
        q["shoulder_pan"] = joints["shoulder_pan"] + delta
        arm.send_joints(q)
        time.sleep(1.0)
    p, _ = SO101Kinematics().fk([joints[n] for n in ARM_JOINTS])
    print(f"our FK says the gripper frame is at {np.round(p, 1).tolist()} mm (table frame)")
    try:
        arm.twin.set_pose([0.19, 0.0, 0.06, 0.0, 3.14159, 0.0], motion="lin", plan_only=True)
        print("set_pose(plan_only) accepted: Cyberwave Cartesian planning is available for this twin")
    except Exception as exc:  # report, do not fail: we have our own IK
        print(f"set_pose not available ({exc}); using Sketch Butler's own IK, which is the default anyway")
    arm.close()


def cmd_sim_setup(args):
    """Put a camera, 4 ArUco markers and a sheet of paper into the Cyberwave sim."""
    import cv2

    from .calibration import compute_homography, detect_markers
    from .sim_scene import CAMERA_NAME, CAMERA_PITCH_CANDIDATES, SimScene, grab_sim_frame

    b = _butler(args, backend="cyberwave")  # playground: nothing billed yet
    cfg = b.cfg
    if args.paper_xy:
        cfg.sim_scene.paper_xy_mm = list(args.paper_xy)
    if args.paper_angle is not None:
        cfg.sim_scene.paper_angle_deg = args.paper_angle
    arm = b.backend
    scene = SimScene(arm.cw, arm.environment_uuid, arm.twin, b.kin, cfg.sim_scene, cfg.camera.aruco_markers_mm)
    cam = scene.build()
    print(f"scene ready: camera twin {cam.uuid}, state in {cfg.sim_scene.state_file}")
    if args.no_sim:
        return
    print("starting the MuJoCo simulation (0.01 credits a minute) ...")
    arm.cw.affect("simulation")
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pitches = [scene.state.get("camera_pitch_deg", cfg.sim_scene.camera_pitch_deg)]
    pitches += [p for p in CAMERA_PITCH_CANDIDATES if p not in pitches]
    for pitch in pitches:
        scene.add_camera(pitch)
        frame = grab_sim_frame(cam)
        path = out / f"sim-overhead-pitch{pitch:+.0f}.png"
        cv2.imwrite(str(path), frame)
        seen = detect_markers(frame, cfg.camera.aruco_dict)
        print(f"pitch {pitch:+.0f}: frame {frame.shape[1]}x{frame.shape[0]} -> {path}; markers seen {sorted(seen)}")
        if all(i in seen for i in cfg.camera.aruco_markers_mm):
            break
    else:
        print("could not see all 4 markers; open the saved frames, then adjust sim_scene.camera_* in config.yaml")
        return 1
    H, err = compute_homography(frame, cfg.camera.aruco_markers_mm, cfg.camera.aruco_dict)
    hpath = Path(cfg.camera.homography_file)
    hpath.parent.mkdir(parents=True, exist_ok=True)
    np.save(hpath, H)
    print(f"saved {hpath}; marker reprojection error {err:.2f} mm")
    b._H = H
    pl, paper = b.find_placement(frame)
    print(pl.describe())
    print(f'set camera.overhead_source: "cwtwin:{CAMERA_NAME}" and draw.paper_mode: auto in config.yaml to draw from the sim camera')


def cmd_agent(args):
    from .agent import Agent
    from .voice import make_say, typed_lines, whisper_lines

    b = _butler(args, realtime=True)
    cfg = b.cfg.agent
    say = make_say(cfg.tts)
    agent = Agent(b, say)
    lines = whisper_lines(cfg.whisper_model, cfg.wake_word) if cfg.stt == "whisper" else typed_lines()
    print("Talk to the butler (Ctrl-D to quit). Say or type 'stop' at any time.")
    for text in lines:
        agent.respond(text)


def main(argv=None):
    p = argparse.ArgumentParser(prog="butler", description="Sketch Butler for the SO-101")
    p.add_argument("-c", "--config", default=None, help="config YAML (default ./config.yaml if present)")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--backend", choices=["sim", "cyberwave"], help="override arm.backend")
    p.add_argument("--mode", choices=["playground", "simulation", "live"], help="override arm.cyberwave_mode")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("reach", help="print where the pen can reach straight down")
    s.set_defaults(fn=cmd_reach)
    s = sub.add_parser("markers", help="write a printable ArUco marker sheet")
    s.add_argument("--out", default="markers.png")
    s.set_defaults(fn=cmd_markers)
    s = sub.add_parser("calibrate-camera", help="overhead pixels -> table mm from the 4 markers")
    s.add_argument("--image", help="use a saved overhead image instead of the camera")
    s.set_defaults(fn=cmd_calibrate_camera)
    s = sub.add_parser("grid-test", help="touch a 3x3 grid and build the correction table")
    s.add_argument("--no-input", action="store_true")
    s.set_defaults(fn=cmd_grid_test)
    s = sub.add_parser("find-paper", help="find the paper and show where the drawing goes")
    s.add_argument("--image")
    s.add_argument("--out", default="paper.png")
    s.set_defaults(fn=cmd_find_paper)
    for name, fn, help_ in (
        ("preview", cmd_preview, "make the drawing preview only (no arm)"),
        ("draw", cmd_draw, "find the paper and draw"),
        ("sim-demo", cmd_sim_demo, "offline end-to-end run with a fake camera"),
    ):
        s = sub.add_parser(name, help=help_)
        g = s.add_mutually_exclusive_group()
        g.add_argument("--photo")
        g.add_argument("--pattern", choices=["square", "circle", "spiral", "grid"])
        g.add_argument("--subject", help='draw anything, e.g. "a cat" (Claude sketches it)')
        s.add_argument("--style", choices=["stipple", "dotted", "lines", "cmyk"])
        if name == "sim-demo":
            s.add_argument("--paper-xy", type=float, nargs=2, default=[200.0, 40.0])
            s.add_argument("--paper-angle", type=float, default=25.0)
        s.set_defaults(fn=fn)
    s = sub.add_parser("fetch", help="find an object and hand it over")
    s.add_argument("item")
    s.set_defaults(fn=cmd_fetch)
    s = sub.add_parser("home", help="move the arm home")
    s.set_defaults(fn=cmd_home)
    s = sub.add_parser("cw-check", help="check the Cyberwave twin connection and joint names")
    s.set_defaults(fn=cmd_cw_check)
    s = sub.add_parser("sim-setup", help="add an overhead camera, markers and paper to the Cyberwave sim")
    s.add_argument("--paper-xy", type=float, nargs=2, help="paper centre in table mm")
    s.add_argument("--paper-angle", type=float, help="paper angle in degrees")
    s.add_argument("--no-sim", action="store_true", help="only build the scene; don't start MuJoCo")
    s.set_defaults(fn=cmd_sim_setup)
    s = sub.add_parser("agent", help="talk to the butler (typed, or voice with stt: whisper)")
    s.set_defaults(fn=cmd_agent)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
