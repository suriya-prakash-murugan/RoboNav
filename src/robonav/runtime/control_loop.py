"""Sensors -> policy -> supervisor -> mission -> robot, ten times a second."""
from collections import Counter
from dataclasses import dataclass

from robonav.envs.navigation_env import STOP_ACTION
from robonav.geometry import goal_in_robot_frame
from robonav.perception.observation import InvalidScan, build_observation
from robonav.policies.base import Policy
from robonav.robot_spec import DT, action_to_command
from robonav.runtime.mission import Event, Mission, State
from robonav.runtime.policy_runner import PolicyRunner
from robonav.runtime.robot import RobotInterface, SensorData
from robonav.safety.supervisor import Decision, SafetySupervisor


@dataclass(frozen=True)
class DriveResult:
    state: State             # how the mission ended
    seconds: float
    interventions: Counter   # reason -> how many steps the supervisor changed
    events: list[Event]      # every change of state

    @property
    def reached_goal(self) -> bool:
        return self.state is State.GOAL_REACHED


class ControlLoop:
    def __init__(self, robot: RobotInterface, policy: Policy, supervisor: SafetySupervisor):
        self.robot = robot
        self.runner = PolicyRunner(policy)
        self.supervisor = supervisor
        self.prev_action = STOP_ACTION

    def drive_to(self, goal_x: float, goal_y: float, max_seconds: float = 60.0) -> DriveResult:
        self.prev_action = STOP_ACTION
        interventions = Counter()
        started = self.robot.now()
        mission = Mission(goal_x, goal_y, started, max_seconds)
        try:
            self.runner.reset()
            self.runner.warm_up()
            while not mission.finished:
                decision = self.step(mission)
                if decision.reason and not mission.finished:
                    interventions[decision.reason] += 1
        finally:
            self.robot.stop()  # always, even if something above crashed
        return DriveResult(
            mission.state, self.robot.now() - started, interventions, mission.events
        )

    def step(self, mission: Mission) -> Decision:
        """One control step: look, think, check, act."""
        # 1. Look
        data = self.robot.read()

        # 2. Think
        action = self._think(data, mission)

        # 3. Check
        v, omega = action_to_command(action)
        decision = self.supervisor.check(v, omega, data, self.robot.now())
        if self.runner.too_slow:
            decision = Decision(0.0, 0.0, decision.reason or "policy too slow")
        state = mission.update(self.robot.now(), data.pose, decision.reason)

        # 4. Act
        if mission.finished:
            return decision
        if state is State.NAVIGATING:
            self.robot.send(decision.v, decision.omega)
            self.prev_action = action
        else:
            self.robot.stop()
            self.prev_action = STOP_ACTION
        self.robot.wait(DT)
        return decision

    def _think(self, data: SensorData, mission: Mission):
        try:
            goal = goal_in_robot_frame(data.pose, mission.goal_x, mission.goal_y)
            obs = build_observation(data.scan, goal, data.v, data.omega, self.prev_action)
            return self.runner.predict(obs)
        except InvalidScan:
            return STOP_ACTION  # the policy can't see; the supervisor will say why