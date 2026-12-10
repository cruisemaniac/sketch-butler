import numpy as np
import pytest

from sketch_butler.kinematics import ARM_JOINTS, DOWN, SO101Kinematics


@pytest.fixture(scope="module")
def kin():
    return SO101Kinematics(tool_offset_mm=40.0)


def test_zero_pose_points_forward(kin):
    p, a = kin.fk([0, 0, 0, 0, 0])
    assert p[0] > 300 and abs(p[1]) < 0.01
    assert a[0] > 0.99


def test_pan_moves_left_for_positive_y_targets(kin):
    r = kin.ik((180, 60, 5))
    assert r.ok
    p, a = kin.fk([r.joints[n] for n in ARM_JOINTS])
    assert np.allclose(p, (180, 60, 5), atol=1.0)
    assert a @ DOWN > 0.999


@pytest.mark.parametrize("target", [(150, -60, 0), (190, 0, 0), (250, 60, 0), (200, 40, 15)])
def test_ik_round_trip_on_drawing_area(kin, target):
    r = kin.ik(target)
    assert r.ok, r
    p, _ = kin.fk([r.joints[n] for n in ARM_JOINTS])
    assert np.linalg.norm(p - np.array(target)) < 1.0


def test_unreachable_is_reported(kin):
    assert not kin.ik((500, 0, 0)).ok


def test_joint_limits_respected(kin):
    r = kin.ik((260, 100, 0))
    q = np.array([r.joints[n] for n in ARM_JOINTS])
    assert np.all(q >= kin.lower - 1e-9) and np.all(q <= kin.upper + 1e-9)
