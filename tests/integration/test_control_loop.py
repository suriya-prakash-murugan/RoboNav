from dataclasses import replace

import numpy as np
import pytest

from robonav.evaluation.runner import run_episode
from robonav.evaluation.splits import load_split
from robonav.geometry import Pose
from robonav.policies.base import Policy
from robonav.policies.reactive import ReactivePolicy
from robonav.runtime.control_loop import ControlLoop
from robonav.runtime.sim_robot import SimRobot
from robonav.safety.supervisor import SafetySupervisor
from robonav.sim.scenario import Scenario
from robonav.sim.world import Circle, World

EMPTY_ROOM = Scenario(World(), Pose(1, 2.5, 0), 4, 2.5)
BLOCKED_ROOM = Scenario(World(obstacles=(Circle(2.5, 2.5, 0.3),)), Pose(1, 2.5, 0), 4, 2.5)


class FullSpeedAhead(Policy):
    name = "full speed"

    def predict(self, obs):
        return np.array([1.0, 0.0], dtype=np.float32)


class BrokenPolicy(Policy):
    name = "broken"

    def predict(self, obs):
        raise RuntimeError("the network crashed")


class BrokenLidarRobot(SimRobot):
    def read(self):
        return replace(super().read(), scan=np.full(360, np.nan))


def drive(robot, policy, max_seconds=60.0):
    return ControlLoop(robot, policy, SafetySupervisor()).drive_to(4, 2.5, max_seconds)


def test_reaches_the_goal_and_stops():
    robot = SimRobot(EMPTY_ROOM)
    result = drive(robot, FullSpeedAhead())
    assert result.reached_goal
    assert not result.interventions
    robot.wait(1.0)
    assert robot.v == 0.0


def test_supervisor_overrules_a_reckless_policy():
    robot = SimRobot(BLOCKED_ROOM)
    result = drive(robot, FullSpeedAhead(), max_seconds=15)
    assert not result.reached_goal
    assert result.interventions["too close"] > 0
    assert robot.clearance >= 0.04


def test_broken_lidar_keeps_the_robot_still():
    robot = BrokenLidarRobot(EMPTY_ROOM)
    result = drive(robot, FullSpeedAhead(), max_seconds=2)
    assert result.interventions["bad scan"] == 20
    assert robot.pose == EMPTY_ROOM.start


def test_robot_is_stopped_when_our_code_crashes():
    robot = SimRobot(EMPTY_ROOM)
    robot.send(0.2, 0.0)
    robot.wait(0.4)
    with pytest.raises(RuntimeError):
        drive(robot, BrokenPolicy())
    assert robot.target == (0.0, 0.0)


@pytest.mark.parametrize("room", [0, 1, 2])
def test_same_result_as_the_training_env(room):
    scenario = load_split("validation")[room]
    loop = ControlLoop(SimRobot(scenario), ReactivePolicy(), SafetySupervisor())
    result = loop.drive_to(scenario.goal_x, scenario.goal_y)
    episode = run_episode(ReactivePolicy(), scenario)
    assert result.reached_goal == (episode.outcome == "success")
    assert result.seconds == pytest.approx(episode.seconds)