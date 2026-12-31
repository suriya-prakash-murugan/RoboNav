"""Sensors -> policy -> supervisor -> robot, ten times a second."""
from collections import Counter
from dataclasses import dataclass

from robonav.envs.navigation_env import GOAL_TOLERANCE, STOP_ACTION
from robonav.geometry import goal_in_robot_frame
from robonav.perception.observation import InvalidScan, build_observation
from robonav.policies.base import Policy
from robonav.robot_spec import DT, action_to_command
from robonav.runtime.policy_runner import PolicyRunner
from robonav.runtime.robot import RobotInterface
from robonav.safety.supervisor import Decision, SafetySupervisor


@dataclass(frozen=True)
class DriveResult:
    reached_goal: bool
    seconds: float
    interventions: Counter  # reason -> how many steps the supervisor changed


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
        reached = False
        try:
            self.runner.reset()
            self.runner.warm_up()
            while not reached and self.robot.now() - started < max_seconds - 1e-9:
                decision = self.step(goal_x, goal_y)
                if decision.reason:
                    interventions[decision.reason] += 1
                reached = self._distance(goal_x, goal_y) <= GOAL_TOLERANCE
        finally:
            self.robot.stop()  # always, even if something above crashed
        return DriveResult(reached, self.robot.now() - started, interventions)

    def step(self, goal_x: float, goal_y: float) -> Decision:
        """One control step: look, think, check, act."""
        # 1. Look
        data = self.robot.read()

        # 2. Think
        try:
            goal = goal_in_robot_frame(data.pose, goal_x, goal_y)
            obs = build_observation(data.scan, goal, data.v, data.omega, self.prev_action)
            action = self.runner.predict(obs)
        except InvalidScan:
            action = STOP_ACTION  # the policy can't see; the supervisor will say why
        self.prev_action = action

        # 3. Check
        v, omega = action_to_command(action)
        decision = self.supervisor.check(v, omega, data, self.robot.now())
        if self.runner.too_slow:
            decision = Decision(0.0, 0.0, decision.reason or "policy too slow")

        # 4. Act
        self.robot.send(decision.v, decision.omega)
        self.robot.wait(DT)
        return decision

    def _distance(self, goal_x: float, goal_y: float) -> float:
        return goal_in_robot_frame(self.robot.read().pose, goal_x, goal_y).distance