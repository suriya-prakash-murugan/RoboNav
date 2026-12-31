import time

import numpy as np

from robonav.geometry import Pose
from robonav.policies.base import Policy
from robonav.runtime.control_loop import ControlLoop
from robonav.runtime.mission import State
from robonav.runtime.sim_robot import SimRobot
from robonav.safety.supervisor import SafetySupervisor
from robonav.sim.scenario import Scenario
from robonav.sim.world import World

EMPTY_ROOM = Scenario(World(), Pose(1, 2.5, 0), 4, 2.5)


class SometimesSlow(Policy):
    """Drives straight ahead, but thinks for too long on the chosen calls."""

    name = "sometimes slow"

    def __init__(self, slow_calls, seconds=0.08):
        self.slow_calls = slow_calls
        self.seconds = seconds
        self.calls = 0

    def reset(self):
        self.calls = 0  # so the warm-up isn't counted

    def predict(self, obs):
        self.calls += 1
        if self.calls in self.slow_calls:
            time.sleep(self.seconds)
        return np.array([1.0, 0.0], dtype=np.float32)


class PressesButton(SometimesSlow):
    """Stands in for a person who presses the emergency stop after 1 second."""

    def __init__(self, supervisor):
        super().__init__(slow_calls=[])
        self.supervisor = supervisor

    def predict(self, obs):
        if self.calls == 10:
            self.supervisor.press_emergency_stop()
        return super().predict(obs)


def test_one_late_answer_does_not_stop_the_robot():
    robot = SimRobot(EMPTY_ROOM)
    loop = ControlLoop(robot, SometimesSlow([10]), SafetySupervisor())
    result = loop.drive_to(4, 2.5)
    assert result.reached_goal
    assert not result.interventions


def test_policy_that_hangs_stops_the_robot():
    robot = SimRobot(EMPTY_ROOM)
    loop = ControlLoop(robot, SometimesSlow([10], seconds=1.0), SafetySupervisor())
    result = loop.drive_to(4, 2.5, max_seconds=2)
    assert result.interventions["policy too slow"] >= 5
    assert robot.v == 0.0


def test_emergency_stop_during_a_drive():
    robot, supervisor = SimRobot(EMPTY_ROOM), SafetySupervisor()
    result = ControlLoop(robot, PressesButton(supervisor), supervisor).drive_to(4, 2.5, 5)
    assert not result.reached_goal
    assert result.interventions["emergency stop"] >= 35
    assert robot.v == 0.0

def test_robot_drives_on_after_a_hang():
    robot = SimRobot(EMPTY_ROOM)
    loop = ControlLoop(robot, SometimesSlow([10], seconds=0.4), SafetySupervisor())
    result = loop.drive_to(4, 2.5)
    assert result.reached_goal
    assert [event.state for event in result.events] == [
        State.NAVIGATING, State.SAFETY_STOP, State.NAVIGATING, State.GOAL_REACHED,
    ]