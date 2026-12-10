# Sketch Butler

An SO-101 desk assistant built on [Cyberwave](https://cyberwave.com) for the Cyberwave Builders Program, Cohort 3.

Say **"Butler, draw me."** It takes your photo, finds the sheet of paper wherever you dropped it on the desk, picks up its pen, and stipples your portrait dot by dot, retro style. Say **"Butler, hand me the scissors"** and it finds them with a vision-language model, picks them up and puts them in your open palm.

Status: written and tested offline against a kinematic simulator (31 tests). Next step is the Cyberwave playground twin, then the real arm (arriving about 15 Dec 2026).

## How it uses Cyberwave

| Cyberwave piece | Used for |
|---|---|
| SO-101 digital twin (`the-robot-studio/so101`) | Every arm command goes to the twin through the Cyberwave Python SDK (`twin.set_joints`) |
| `cw.affect("playground" / "simulation" / "live")` | Same code drives the browser playground, MuJoCo, or the real arm: one config switch |
| Edge pairing (`cyberwave pair`) and dashboard calibration | Brings the real arm online behind the same twin |
| Twin cameras (`twin.capture_frame`) | Optional camera source (`"cyberwave:<sensor_id>"`) instead of a local webcam |
| `cyberwave/standard-cam` + `cyberwave/fiducial_marker` + `cyberwave/cube` | `butler sim-setup` builds the drawing table in the MuJoCo sim: overhead camera, the 4 ArUco markers and a sheet of paper, so paper finding runs before the arm arrives |
| Cartesian `set_pose` | `butler cw-check` probes it; Sketch Butler ships its own IK so it works either way |
| Local Teleop, recording, datasets, SmolVLA cloud training | Planned stretch: a learned pen pick trained from teleop demos with the leader arm |

## Architecture

```
voice / keyboard ──> agent.py (Claude tool use) ──> butler.py skills ──> safety.py ──> arm.py ──> Cyberwave twin
                                                       │                                       (playground, MuJoCo, real)
          overhead camera ──> calibration.py (ArUco homography) ──> paper.py (find sheet, fit drawing)
          front camera ──> stipple.py / lineart.py ──> strokes.py ──> motion.py + kinematics.py (URDF IK)
```

* **kinematics.py**: forward and inverse kinematics from the SO-101 URDF. Damped least squares on tool position plus a straight-down pen. Table frame: x forward from the base axis, y to the arm's left, z up, millimetres.
* **safety.py**: every motion is validated before it starts (workspace box, joint limits, IK success), ramped in small steps under a speed cap, slowed near a detected hand, and halted by a stop flag. "The LLM is the brain; safety is your code."
* **paper.py**: finds the largest bright quadrilateral in the overhead image (ignoring the calibration markers), maps it to millimetres, and fits the biggest square that is on the paper and inside the ring the pen can reach straight down. The picture's top faces the arm, so the portrait reads the right way up for the sitter.
* **stipple.py**: weighted Voronoi stippling: dots start where the photo is dark, then Lloyd steps spread them evenly. 1800 dots take about 19 minutes. Styles: `stipple`, `dotted` (outlines made of dots), `lines`.
* **butler.py**: the skills. Each plans and IK-solves its whole motion before the arm moves.
* **agent.py**: Claude (`claude-opus-5-5`, low effort for snappy replies) chooses among `draw_portrait`, `draw_pattern`, `fetch`, `go_home`. The word "stop" is handled locally and never waits for the model.

### What the SO-101 can reach

A five-joint arm can only point the pen straight down within a ring around its base: roughly 150 to 260 mm from the base axis, and only up to about 80 mm above the table (`butler reach` prints the map). That is why the drawing area, the pen holder and the travel height all stay low and inside that ring.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all,dev]"
cp config.example.yaml config.yaml
export CYBERWAVE_API_KEY=...     # from the Cyberwave dashboard
export ANTHROPIC_API_KEY=...     # for the agent
export GEMINI_API_KEY=...        # for fetch (Gemini Robotics-ER pointing)
```

## Try it with no hardware

```bash
pytest                                   # 37 tests, about 12 s
butler sim-demo --photo me.jpg           # fake overhead camera, paper at an angle, full stipple run
butler sim-demo --pattern spiral --style dotted --paper-xy 210 -30 --paper-angle 60
butler preview --photo me.jpg            # just the drawing preview
butler preview --subject "a cat"         # Claude sketches a cat, drawn in dots (needs ANTHROPIC_API_KEY)
butler preview --photo me.jpg --style cmyk   # colour dots: yellow, cyan, magenta, black layers (preview only for now)
```

Each run writes a folder under `runs/` with `preview.png`, `drawing.svg`, `plan.txt` and, for the sim demo, `sim_result.png`: the overhead view with every point the simulated pen tip touched.

## On the Cyberwave playground

```bash
butler cw-check                          # connects to the twin, reads and maps joint names, wiggles the base
butler --mode playground draw --pattern square --style lines
```

`cw-check` finds the one SO-101 twin in `arm.environment_id` (UUID, slug or name) and never creates a twin. Cyberwave's `set_pose` is not offered for the SO-101 twin yet, so Sketch Butler's own IK drives it with `set_joints`. If `cw-check` reports unmatched joint names, set `arm.joint_names` in `config.yaml`.

## In the MuJoCo simulation, with a camera

```bash
butler sim-setup                         # adds the camera, 4 markers and A5 paper; starts MuJoCo; calibrates
butler sim-setup --paper-xy 210 -30 --paper-angle 60    # move the paper and check it is found again
```

`sim-setup` places everything relative to the SO-101 twin, saves the camera view to `runs/`, finds the markers and writes `calibration/homography.npy`. Then set `camera.overhead_source: "cwtwin:Sketch Butler overhead cam"` and `arm.cyberwave_mode: simulation` in `config.yaml`, and `butler draw` finds the simulated paper the same way it will find a real one. MuJoCo costs 0.01 Cyberwave credits a minute; the free 50 credits a month cover about 80 hours.

## On the real arm

1. Pair and calibrate the arm in Cyberwave (`cyberwave pair`, then calibrate from the dashboard). Clamp the base to the desk.
2. Mount the overhead camera (720p Logitech, or a phone stream) looking straight down at the desk.
3. `butler markers`, print, and tape the 4 markers at the positions in `config.yaml`. Keep paper off the markers.
4. `butler calibrate-camera` (overhead pixels to table mm).
5. Stand the pen upright, tip down, in a hole at the `rack` position (any drilled block works for now).
6. `butler --mode live grid-test`: the arm dots a 3 x 3 grid; type where each dot landed. This builds the correction table and is where you tune `draw.z_down_mm`.
7. `butler --mode live find-paper` then `butler --mode live draw --pattern circle`, then `butler --mode live agent`.

## Later

* Several pens in a 3D-printed holder and per-colour stipple layers (the code already plans dots per pen layer).
* SmolVLA pen pick trained in Cyberwave from leader-arm teleop demos.

## Credits

SO-101 URDF from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache 2.0), see `sketch_butler/assets/NOTICE`.
