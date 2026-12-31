"""Gymnasium environment for goal navigation."""
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from robonav.envs.rewards import RewardConfig, compute_reward
from robonav.geometry import goal_in_robot_frame
from robonav.kinematics import limit_change, step_pose
from robonav.perception.observation import OBS_SIZE, build_observation
from robonav.robot_spec import (
    DT,
    MAX_ANGULAR_ACCEL,
    MAX_LINEAR_ACCEL,
    action_to_command,
)
from robonav.sim.lidar import Lidar
from robonav.sim.scenario import random_scenario

GOAL_TOLERANCE = 0.2  # metres
STOP_ACTION = np.array([-1.0, 0.0], dtype=np.float32)


class NavigationEnv(gym.Env):
    metadata: ClassVar = {"render_modes": []}

    def __init__(self, reward_config: RewardConfig | None = None, max_steps: int = 600):
        super().__init__()
        self.reward_config = reward_config or RewardConfig()
        self.max_steps = max_steps
        self.observation_space = spaces.Box(-1.0, 1.0, (OBS_SIZE,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.lidar = Lidar()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        given = (options or {}).get("scenario")
        self.scenario = given or random_scenario(self.np_random)
        self.pose = self.scenario.start
        self.v = 0.0
        self.omega = 0.0
        self.prev_action = STOP_ACTION.copy()
        self.steps = 0
        self.lidar.reset()
        return self._observation(), {}

    def step(self, action):
        # 1. Action -> speeds, limited by acceleration
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        target_v, target_omega = action_to_command(action)
        self.v = limit_change(self.v, target_v, MAX_LINEAR_ACCEL * DT)
        self.omega = limit_change(self.omega, target_omega, MAX_ANGULAR_ACCEL * DT)

        # 2. Move the robot
        prev_distance = self._goal().distance
        self.pose = step_pose(self.pose, self.v, self.omega, DT)
        self.steps += 1

        # 3. What happened?
        goal = self._goal()
        clearance = self.scenario.world.clearance(self.pose.x, self.pose.y)
        collided = bool(clearance <= 0)
        reached_goal = bool(not collided and goal.distance <= GOAL_TOLERANCE)

        # 4. Score it
        reward, terms = compute_reward(
            self.reward_config,
            prev_distance=prev_distance,
            distance=goal.distance,
            bearing=goal.bearing,
            clearance=clearance,
            action=action,
            prev_action=self.prev_action,
            reached_goal=reached_goal,
            collided=collided,
        )
        self.prev_action = action

        # 5. Is the episode over?
        terminated = collided or reached_goal
        truncated = not terminated and self.steps >= self.max_steps
        info = {
            "is_success": reached_goal,
            "collided": collided,
            "clearance": clearance,
            "distance": goal.distance,
            "reward_terms": terms,
        }
        return self._observation(), float(reward), terminated, truncated, info

    def _goal(self):
        return goal_in_robot_frame(self.pose, self.scenario.goal_x, self.scenario.goal_y)

    def _observation(self) -> np.ndarray:
        scan = self.lidar.read(self.pose, self.scenario.world)
        return build_observation(scan, self._goal(), self.v, self.omega, self.prev_action)