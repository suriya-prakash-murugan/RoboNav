import math

import pytest

from robonav.geometry import Pose, goal_in_robot_frame


def test_goal_straight_ahead():
    g = goal_in_robot_frame(Pose(0, 0, 0), 2, 0)
    assert (g.forward, g.left, g.bearing) == pytest.approx((2, 0, 0))


def test_goal_on_the_left_has_positive_bearing():
    g = goal_in_robot_frame(Pose(0, 0, 0), 0, 1)
    assert g.bearing == pytest.approx(math.pi / 2)


def test_phase0_hand_example():
    g = goal_in_robot_frame(Pose(1, 1, math.pi / 2), 3, 2)
    assert (g.forward, g.left) == pytest.approx((1, -2))
    assert g.distance == pytest.approx(math.sqrt(5))
    assert math.degrees(g.bearing) == pytest.approx(-63.43, abs=0.01)

def test_goal_when_facing_backwards():
    g = goal_in_robot_frame(Pose(2, 1, math.pi), 1, 2)
    assert (g.forward, g.left) == pytest.approx((1, -1))
    assert g.distance == pytest.approx(math.sqrt(2))
    assert math.degrees(g.bearing) == pytest.approx(-45)