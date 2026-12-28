import numpy as np
import pytest

from robonav.geometry import RelativeGoal
from robonav.perception.observation import build_observation
from robonav.policies.random_policy import RandomPolicy
from robonav.policies.reactive import ReactivePolicy

EMPTY = np.full(360, 3.5)


def act(scan, goal):
    obs = build_observation(scan, goal, 0.0, 0.0, np.zeros(2))
    return ReactivePolicy().predict(obs)


def test_random_policy_repeats_with_the_same_seed():
    a, b = RandomPolicy(seed=1), RandomPolicy(seed=1)
    assert np.array_equal(a.predict(None), b.predict(None))


def test_goal_ahead_drives_straight_at_full_speed():
    assert act(EMPTY, RelativeGoal(2, 0)) == pytest.approx([1, 0], abs=1e-3)


def test_goal_on_the_left_turns_left():
    assert act(EMPTY, RelativeGoal(1, 1))[1] > 0


def test_goal_on_the_right_turns_right():
    assert act(EMPTY, RelativeGoal(1, -1))[1] < 0


def test_goal_behind_turns_without_driving():
    speed, turn = act(EMPTY, RelativeGoal(-2, 0.1))
    assert speed == pytest.approx(-1)
    assert turn == pytest.approx(1)


def test_obstacle_ahead_slows_and_turns_away():
    scan = EMPTY.copy()
    scan[:30] = 0.5     # front, and slightly to the left
    scan[-10:] = 0.5
    speed, turn = act(scan, RelativeGoal(2, 0))
    assert speed < 0.5
    assert turn < 0     # the right side is the shorter way round