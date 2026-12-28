import pytest

from robonav.evaluation.runner import EpisodeResult, run_episode, summarize
from robonav.geometry import Pose
from robonav.policies.reactive import ReactivePolicy
from robonav.sim.scenario import Scenario
from robonav.sim.world import World


def result(outcome, seconds=10.0):
    return EpisodeResult(outcome, seconds, 2.0, 0.9, 0.3, 0.1, (1.0,))


def test_straight_drive_in_an_empty_room():
    r = run_episode(ReactivePolicy(), Scenario(World(), Pose(1, 2.5, 0), 3, 2.5))
    assert r.outcome == "success"
    assert r.path_length == pytest.approx(1.8, abs=0.03)
    assert r.path_efficiency > 0.98


def test_rates_are_counted_correctly():
    s = summarize([result("success"), result("success"), result("collision"), result("timeout")])
    assert (s["success_rate"], s["collision_rate"], s["timeout_rate"]) == (0.5, 0.25, 0.25)


def test_time_to_goal_ignores_failures():
    s = summarize([result("success", 10), result("timeout", 60)])
    assert s["time_to_goal_s"] == 10