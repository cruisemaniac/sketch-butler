import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from sketch_butler.butler import Butler
from sketch_butler.generate import draw_subject, strokes_from_json
from sketch_butler.kinematics import SO101Kinematics
from sketch_butler.paper import fixed_placement
from sketch_butler.sim_scene import TableFrame, fit_parameters, quat_to_matrix

CAT = {
    "title": "cat",
    "strokes": [
        [[50 + 30 * math.cos(t), 55 + 30 * math.sin(t)] for t in np.linspace(0, 2 * math.pi, 60)],
        [[30, 30], [25, 10], [42, 26]],
        [[58, 26], [75, 10], [70, 30]],
        [[40, 50]],  # one point: dropped
    ],
}


class FakeClient:
    def __init__(self, payload, stop="end_turn"):
        self.sent = []
        self.payload, self.stop = payload, stop
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.sent.append(kw)
        return SimpleNamespace(stop_reason=self.stop, content=[SimpleNamespace(type="text", text=json.dumps(self.payload))])


def test_strokes_are_normalised_and_cleaned():
    s = strokes_from_json({"strokes": [[[0, 0], [100, 100], [150, -5]], [[1, 2]]]})
    assert len(s) == 1
    assert s[0].min() >= 0 and s[0].max() <= 1


def test_draw_subject_uses_structured_output():
    c = FakeClient(CAT)
    strokes = draw_subject("a cat", client=c)
    assert len(strokes) == 3
    sent = c.sent[0]
    assert sent["model"] == "claude-opus-5-5"
    assert sent["output_config"]["format"]["type"] == "json_schema"
    assert "a cat" in sent["messages"][0]["content"]


def test_draw_subject_refusal():
    with pytest.raises(ValueError):
        draw_subject("x", client=FakeClient(CAT, stop="refusal"))


def test_subject_plans_as_dots_on_paper(cfg):
    b = Butler(cfg)
    d = cfg.draw
    pl = fixed_placement(d.paper_center_mm, 30.0, d.drawing_size_mm)
    plan = b.plan_sketch(subject="a cat", placement=pl, draw_client=FakeClient(CAT), sign=False)
    assert plan.stats["style"] == "dotted"
    assert len(plan.dots01) and sum(len(L) for L in plan.dots01) > 50
    assert (plan.out_dir / "preview.png").exists()


def test_fit_parameters_matches_template_keys():
    t = {"key": "k", "parameters_schema": {"properties": {"family": {}, "marker_id": {}, "marker_size_m": {}}}}
    got = fit_parameters(t, {"family|dictionary": "aruco_4x4_50", "marker_id|id": 2, "size|marker_size": 0.05, "nope": 1})
    assert got == {"family": "aruco_4x4_50", "marker_id": 2, "marker_size_m": 0.05}


def test_table_frame_follows_arm_pose():
    kin = SO101Kinematics(tool_offset_mm=0.0)
    yaw = math.radians(90)
    rot = {"w": math.cos(yaw / 2), "x": 0, "y": 0, "z": math.sin(yaw / 2)}
    twin = SimpleNamespace(_get_current_position=lambda: {"x": 1.0, "y": 2.0, "z": 0.0}, _get_current_rotation=lambda: rot)
    f = TableFrame.from_twin(twin, kin)
    # the FK reach direction at q = 0 is table +x; in the world it must be the arm's heading
    tip_mm, _ = kin.fk(np.zeros(5))
    w = f.to_world(tip_mm)
    urdf_tip = kin._urdf_forward.T @ (tip_mm / 1000.0)
    expect = np.array([1.0, 2.0, 0.0]) + quat_to_matrix(rot) @ urdf_tip
    assert np.allclose(w, expect)
    assert np.allclose(f.to_world((0, 0, 0)), [1.0, 2.0, 0.0])


def test_table_frame_applies_sim_base_yaw():
    """Cyberwave's MuJoCo SO-101 reaches along world -y with the twin at
    identity (measured with the sim camera), so with the default base yaw
    table forward (+x) is world -y and the arm's left (+y) is world +x."""
    from sketch_butler.sim_scene import SimSceneConfig

    kin = SO101Kinematics(tool_offset_mm=0.0)
    ident = {"w": 1.0, "x": 0, "y": 0, "z": 0}
    twin = SimpleNamespace(_get_current_position=lambda: {"x": 0.0, "y": -0.03, "z": 0.0}, _get_current_rotation=lambda: ident)
    f = TableFrame.from_twin(twin, kin, SimSceneConfig().arm_base_yaw_deg)
    assert np.allclose(f.to_world((200, 0, 0)), [0.0, -0.23, 0.0], atol=1e-3)
    assert np.allclose(f.to_world((0, 100, 0)), [0.1, -0.03, 0.0], atol=1e-3)
    # the FK tip at q = 0 lands along world -y too
    tip_mm, _ = kin.fk(np.zeros(5))
    w = f.to_world(tip_mm)
    assert w[1] < -0.3 and abs(w[0]) < 0.01
    # objects keep their angle relative to the arm: table yaw 0 is world yaw -90
    assert math.isclose(f.world_yaw(0.0), -90.0, abs_tol=0.01)
    # and with no base yaw the frame is the twin's own
    assert np.allclose(TableFrame.from_twin(twin, kin).to_world((200, 0, 0)), [0.2, -0.03, 0.0], atol=1e-3)


def test_table_frame_base_offset_is_in_the_arm_frame():
    """The measured base offset (arm x back 15 mm, y left 20 mm) moves the
    table origin; with the -90 deg sim yaw, arm +y is world +x."""
    kin = SO101Kinematics(tool_offset_mm=0.0)
    ident = {"w": 1.0, "x": 0, "y": 0, "z": 0}
    twin = SimpleNamespace(_get_current_position=lambda: {"x": 0.0, "y": -0.03, "z": 0.0}, _get_current_rotation=lambda: ident)
    f = TableFrame.from_twin(twin, kin, -90.0, (-15.0, 20.0))
    assert np.allclose(f.to_world((0, 0, 0)), [0.020, -0.015, 0.0], atol=2e-4)
    # offsets shift, they do not rotate the frame
    plain = TableFrame.from_twin(twin, kin, -90.0)
    d = f.to_world((200, 50, 0)) - plain.to_world((200, 50, 0))
    assert np.allclose(d, [0.020, 0.015, 0.0], atol=2e-4)
