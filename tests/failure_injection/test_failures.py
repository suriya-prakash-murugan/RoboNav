"""Break one thing at a time. The robot must never crash, and must say what happened."""
import math
import time
from dataclasses import replace

import numpy as np
import pytest

from robonav.geometry import Pose
from robonav.policies.reactive import ReactivePolicy
from robonav.runtime.control_loop import ControlLoop
from robonav.runtime.mission import Mission, State
from robonav.runtime.sim_robot import SimRobot
from robonav.safety.supervisor import SafetySupervisor
from robonav.sim.scenario import Scenario
from robonav.sim.world import Circle, World

GOAL = (4.0, 2.5)
START = Pose(1, 2.5, 0)
OPEN_ROOM = Scenario(World(), START, *GOAL)
BREAKS, WORKS_AGAIN = 3.0, 5.0  # the fault lasts from second 3 to second 5


class FaultyRobot(SimRobot):
    """A robot whose sensors lie for a while."""

    def __init__(self, scenario, fault=None):
        super().__init__(scenario)
        self.fault = fault          # changes the sensor data while broken
        self.speeds = {}            # time -> speed
        self.closest = math.inf     # smallest clearance of the whole drive

    def read(self):
        data = super().read()
        if self.fault and BREAKS <= self.now() < WORKS_AGAIN:
            return self.fault(data, self.last_good)
        self.last_good = data
        return data

    def _tick(self):
        super()._tick()
        self.speeds[round(self.now(), 1)] = self.v
        self.closest = min(self.closest, self.clearance)


class FaultyPolicy(ReactivePolicy):
    """A good controller that misbehaves from its 30th answer to its 34th."""

    def __init__(self, fault):
        super().__init__()
        self.fault = fault
        self.calls = 0

    def reset(self):
        self.calls = 0

    def predict(self, obs):
        self.calls += 1
        return self.fault() if 30 <= self.calls < 35 else super().predict(obs)


class BlindPolicy(ReactivePolicy):
    """Full speed towards the goal, ignoring every obstacle."""

    def predict(self, obs):
        turn = 2 * math.atan2(obs[25], obs[26])
        return np.array([1.0, np.clip(turn, -1, 1)], dtype=np.float32)


def drive(robot, policy=None, supervisor=None):
    loop = ControlLoop(robot, policy or ReactivePolicy(), supervisor or SafetySupervisor())
    return loop.drive_to(*GOAL)


def assert_stopped_then_arrived(result, robot, reason):
    assert reason in [e.reason for e in result.events if e.state is State.SAFETY_STOP]
    assert min(robot.speeds[t / 10] for t in range(30, 60)) == 0.0  # it stood still
    assert result.reached_goal                                      # and then drove on
    assert robot.closest > 0


def test_01_lidar_freezes():
    robot = FaultyRobot(OPEN_ROOM, lambda data, last_good: replace(
        data, scan=last_good.scan, scan_time=last_good.scan_time))
    assert_stopped_then_arrived(drive(robot), robot, "stale data")


def test_02_scan_is_full_of_nan():
    robot = FaultyRobot(OPEN_ROOM, lambda data, _: replace(data, scan=np.full(360, np.nan)))
    assert_stopped_then_arrived(drive(robot), robot, "bad scan")


def test_03_lidar_is_covered():
    robot = FaultyRobot(OPEN_ROOM, lambda data, _: replace(data, scan=np.zeros(360)))
    assert_stopped_then_arrived(drive(robot), robot, "blind sensor")


def test_04_odometry_is_nan():
    robot = FaultyRobot(OPEN_ROOM, lambda data, _: replace(data, pose=Pose(math.nan, 0, 0)))
    assert_stopped_then_arrived(drive(robot), robot, "bad odometry")


def test_05_policy_answers_nan():
    robot = FaultyRobot(OPEN_ROOM)
    policy = FaultyPolicy(lambda: np.array([np.nan, np.nan], dtype=np.float32))
    assert_stopped_then_arrived(drive(robot, policy), robot, "bad command")


def test_06_policy_hangs():
    def hang():
        time.sleep(0.4)
        return np.zeros(2, dtype=np.float32)

    robot = FaultyRobot(OPEN_ROOM)
    assert_stopped_then_arrived(drive(robot, FaultyPolicy(hang)), robot, "policy too slow")


def test_07_our_program_dies():
    robot = FaultyRobot(OPEN_ROOM)
    loop = ControlLoop(robot, ReactivePolicy(), SafetySupervisor())
    mission = Mission(*GOAL, now=0.0)
    for _ in range(30):
        loop.step(mission)
    assert robot.v > 0.2
    robot.wait(1.2)  # nobody sends commands any more
    assert robot.v == 0.0


def test_08_person_presses_the_emergency_stop():
    supervisor = SafetySupervisor()

    def press():
        supervisor.press_emergency_stop()
        return np.array([1.0, 0.0], dtype=np.float32)

    robot = FaultyRobot(OPEN_ROOM)
    result = drive(robot, FaultyPolicy(press), supervisor)
    assert result.state is State.FAILED
    assert [e.state for e in result.events][-2:] == [State.SAFETY_STOP, State.FAILED]
    assert robot.v == 0.0


def test_09_robot_is_boxed_in():
    ring = tuple(
        Circle(1 + 0.6 * math.cos(a), 2.5 + 0.6 * math.sin(a), 0.2)
        for a in np.arange(12) * math.pi / 6
    )
    robot = FaultyRobot(Scenario(World(obstacles=ring), START, *GOAL))
    result = drive(robot)
    assert result.state is State.FAILED
    assert result.events[-1].reason == "still blocked after 3 retries"
    assert robot.closest > 0


@pytest.mark.parametrize("gap", [0.15, 0.3, 0.6])
def test_10_someone_steps_in_front_of_the_robot(gap):
    class SuddenObstacle(FaultyRobot):
        def _tick(self):
            if self.ticks == 30:
                x = self.pose.x + 0.13 + gap + 0.2  # robot radius + gap + obstacle radius
                self.world = World(obstacles=(Circle(x, self.pose.y, 0.2),))
            super()._tick()

    robot = SuddenObstacle(OPEN_ROOM)
    drive(robot, BlindPolicy())  # only the supervisor can prevent the crash
    assert robot.closest > 0