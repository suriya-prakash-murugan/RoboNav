import numpy as np
import pytest

from robonav.envs.rewards import RewardConfig, compute_reward


def reward(**changes):
    """A quiet step (not moving, nothing nearby) plus any changes."""
    step = {
        "prev_distance": 2.0, "distance": 2.0, "bearing": 0.0, "clearance": 1.0,
        "action": np.zeros(2), "prev_action": np.zeros(2),
        "reached_goal": False, "collided": False,
    }
    return compute_reward(RewardConfig(), **{**step, **changes})


def test_worked_example():
    total, _ = reward(prev_distance=2.02, clearance=0.15, action=np.array([0.2, 0.4]))
    assert total == pytest.approx(0.12)


def test_no_proximity_penalty_when_far_away():
    _, terms = reward(clearance=0.5)
    assert terms["proximity"] == 0


def test_goal_bonus():
    assert reward(reached_goal=True)[0] - reward()[0] == pytest.approx(20)


def test_going_away_and_back_earns_no_progress():
    _, away = reward(prev_distance=2.0, distance=2.5)
    _, back = reward(prev_distance=2.5, distance=2.0)
    assert away["progress"] + back["progress"] == pytest.approx(0)


def test_crashing_is_worse_than_waiting_the_whole_episode():
    waiting = 600 * reward()[0]
    crashing = reward(collided=True)[0]
    assert crashing < waiting