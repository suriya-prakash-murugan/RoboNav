import math

import pytest

from robonav.sim.kinematics import Pose, step_pose


def test_drives_straight():
    p = step_pose(Pose(0, 0, 0), v=0.2, omega=0.0, dt=1.0)
    assert (p.x, p.y, p.theta) == pytest.approx((0.2, 0.0, 0.0))


def test_turns_in_place():
    p = step_pose(Pose(1, 2, 0), v=0.0, omega=1.0, dt=0.5)
    assert (p.x, p.y, p.theta) == pytest.approx((1.0, 2.0, 0.5))


def test_phase0_hand_example():
    p = step_pose(Pose(0, 0, 0), v=0.2, omega=1.0, dt=0.1)
    assert (p.x, p.y, p.theta) == pytest.approx((0.019967, 0.000999, 0.1), abs=1e-6)


def test_quarter_circle_in_ten_steps():
    p = Pose(0, 0, 0)
    for _ in range(10):
        p = step_pose(p, v=0.2, omega=1.0, dt=math.pi / 20)
    assert (p.x, p.y, p.theta) == pytest.approx((0.2, 0.2, math.pi / 2))


def test_heading_wraps_past_180_degrees():
    p = step_pose(Pose(0, 0, 3.1), v=0.0, omega=1.0, dt=0.1)
    assert p.theta == pytest.approx(3.2 - 2 * math.pi)