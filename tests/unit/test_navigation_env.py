import numpy as np
import pytest

from robonav.envs.navigation_env import NavigationEnv
from robonav.geometry import Pose
from robonav.sim.scenario import Scenario
from robonav.sim.world import World


def run(start, goal, action, max_steps=600):
    """Repeat one action until the episode ends."""
    env = NavigationEnv(max_steps=max_steps)
    env.reset(options={"scenario": Scenario(World(), start, *goal)})
    while True:
        _, _, terminated, truncated, info = env.step(np.array(action))
        if terminated or truncated:
            return env, terminated, truncated, info


def test_reset_is_repeatable_and_valid():
    env = NavigationEnv()
    a, _ = env.reset(seed=3)
    b, _ = env.reset(seed=3)
    assert np.array_equal(a, b)
    assert env.observation_space.contains(a)


def test_driving_straight_reaches_the_goal():
    _, terminated, _, info = run(Pose(1, 2.5, 0), (3, 2.5), [1, 0])
    assert terminated and info["is_success"]


def test_driving_into_the_wall_is_a_collision():
    _, terminated, _, info = run(Pose(4, 2.5, 0), (1, 2.5), [1, 0])
    assert terminated and info["collided"] and not info["is_success"]


def test_waiting_is_truncated_not_terminated():
    env, terminated, truncated, _ = run(Pose(1, 2.5, 0), (3, 2.5), [-1, 0], max_steps=10)
    assert truncated and not terminated
    assert env.steps == 10


def test_speed_builds_up_gradually():
    env, *_ = run(Pose(1, 2.5, 0), (3, 2.5), [1, 0], max_steps=1)
    assert env.v == pytest.approx(0.05)


def test_zero_action_still_drives():
    env, *_ = run(Pose(1, 2.5, 0), (3, 2.5), [0, 0], max_steps=10)
    assert env.v == pytest.approx(0.11)