import numpy as np
import pytest

from sketch_butler.arm import SimArm
from sketch_butler.kinematics import SO101Kinematics
from sketch_butler.safety import EmergencyStop, SafeArm, UnsafeTarget


def make(cfg):
    backend = SimArm(start=dict(cfg.arm.home_joints))
    return SafeArm(backend, SO101Kinematics(), cfg.arm, cfg.safety), backend


def test_home_pose_is_inside_workspace(cfg):
    arm, _ = make(cfg)
    arm.check_point(arm.tool_position())


def test_ramp_reaches_goal_in_small_steps(cfg):
    arm, backend = make(cfg)
    goal = dict(cfg.arm.home_joints, shoulder_pan=0.5)
    arm.move_joints(goal)
    qs = np.array([[j[n] for n in goal] for _, j, _ in backend.log])
    assert np.allclose(qs[-1], list(goal.values()))
    assert np.max(np.abs(np.diff(qs, axis=0))) <= cfg.safety.max_step_rad + 1e-9


def test_rejects_joint_target_outside_limits(cfg):
    arm, backend = make(cfg)
    with pytest.raises(UnsafeTarget):
        arm.move_joints(dict(cfg.arm.home_joints, elbow_flex=3.0))
    assert backend.log == []


def test_rejects_point_outside_box(cfg):
    arm, _ = make(cfg)
    with pytest.raises(UnsafeTarget):
        arm.check_point((50, 0, 0))
    with pytest.raises(UnsafeTarget):
        arm.check_point((200, 0, -10))


def test_stop_halts_motion(cfg):
    arm, backend = make(cfg)
    arm.stop()
    with pytest.raises(EmergencyStop):
        arm.move_joints(dict(cfg.arm.home_joints, shoulder_pan=0.5))
    assert backend.log == []
    arm.home()  # home clears the stop
