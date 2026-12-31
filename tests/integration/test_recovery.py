import math

import numpy as np
import pytest

from robonav.geometry import Pose
from robonav.policies.base import Policy
from robonav.policies.reactive import ReactivePolicy
from robonav.runtime.control_loop import ControlLoop
from robonav.runtime.mission import State
from robonav.runtime.recorder import Recorder, load_drive
from robonav.runtime.recovery import Recovery
from robonav.runtime.robot import SensorData
from robonav.runtime.sim_robot import SimRobot
from robonav.safety.supervisor import SafetySupervisor
from robonav.sim.scenario import Scenario
from robonav.sim.world import World

EMPTY_ROOM = Scenario(World(), Pose(1, 2.5, 0), 4, 2.5)


class NeverMoves(Policy):
    name = "never moves"

    def predict(self, obs):
        return np.array([-1.0, 0.0], dtype=np.float32)


def sensor_data(scan):
    return SensorData(scan, 0.0, Pose(1, 1, 0), 0.0, 0.0, 0.0)


def test_recovery_turns_towards_the_open_side():
    scan = np.full(360, 0.3)
    scan[45:136] = 3.0  # only the left side is open
    v, omega = Recovery().command(sensor_data(scan), blocked_since=1.0)
    assert v == 0.0
    assert omega > 0


def test_second_recovery_tries_another_direction():
    recovery = Recovery()
    data = sensor_data(np.full(360, 3.0))
    recovery.command(data, blocked_since=1.0)
    recovery.command(data, blocked_since=1.1)
    first, second = recovery.tried
    assert abs(first - second) >= math.radians(50)


def test_blocked_robot_moves_away():
    robot = SimRobot(EMPTY_ROOM)
    result = ControlLoop(robot, NeverMoves(), SafetySupervisor()).drive_to(4, 2.5, 11)
    assert State.BLOCKED in [event.state for event in result.events]
    assert math.hypot(robot.pose.x - 1, robot.pose.y - 2.5) > 0.5


def test_every_step_is_recorded(tmp_path):
    recorder = Recorder(tmp_path / "drive.jsonl")
    loop = ControlLoop(SimRobot(EMPTY_ROOM), ReactivePolicy(), SafetySupervisor(), recorder)
    result = loop.drive_to(4, 2.5)
    recorder.close()
    steps = load_drive(tmp_path / "drive.jsonl")
    assert steps[0]["x"] == 1.0
    assert steps[-1]["state"] == "goal reached"
    assert steps[-1]["time"] == pytest.approx(result.seconds)
    assert len(steps) == round(result.seconds * 10) + 1