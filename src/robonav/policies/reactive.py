"""Hand-written controller: head for the goal along the clearest direction."""
import math

import numpy as np

from robonav.geometry import wrap_angle
from robonav.perception.observation import GOAL_DISTANCE_SCALE, NUM_SECTORS
from robonav.policies.base import Policy
from robonav.robot_spec import MAX_ANGULAR, RANGE_MAX

SECTOR_ANGLES = np.arange(NUM_SECTORS) * (2 * math.pi / NUM_SECTORS)


class ReactivePolicy(Policy):
    name = "reactive"

    def __init__(self, half_width: float = 0.18, look_ahead: float = 0.8, turn_gain: float = 2.0):
        self.half_width = half_width    # robot radius 0.13 + 0.05 spare
        self.look_ahead = look_ahead    # metres that must be free
        self.turn_gain = turn_gain

    def predict(self, obs: np.ndarray) -> np.ndarray:
        # 1. Turn the observation back into metres and radians
        ranges = obs[:NUM_SECTORS] * RANGE_MAX
        goal_distance = float(obs[24]) * GOAL_DISTANCE_SCALE
        goal_bearing = math.atan2(obs[25], obs[26])

        # 2. Pick the open direction closest to the goal
        needed = min(self.look_ahead, goal_distance)
        directions = [goal_bearing, *SECTOR_ANGLES]
        open_ones = [d for d in directions if self.free_distance(ranges, d) >= needed]
        if open_ones:
            best = min(open_ones, key=lambda d: abs(wrap_angle(d - goal_bearing)))
        else:
            best = max(directions, key=lambda d: self.free_distance(ranges, d))

        # 3. Turn towards it, slowing for sharp turns and close obstacles
        turn = wrap_angle(best)
        speed = max(math.cos(turn), 0.0)
        speed *= min(self.free_distance(ranges, 0.0) / self.look_ahead, 1.0)
        omega = self.turn_gain * turn
        return np.array(
            [2 * speed - 1, np.clip(omega / MAX_ANGULAR, -1, 1)], dtype=np.float32
        )

    def free_distance(self, ranges: np.ndarray, direction: float) -> float:
        """How far the robot could drive in this direction before touching something."""
        angles = SECTOR_ANGLES - direction
        ahead = ranges * np.cos(angles)
        sideways = np.abs(ranges * np.sin(angles))
        in_the_way = (ahead > 0) & (sideways < self.half_width)
        return float(ahead[in_the_way].min()) if in_the_way.any() else RANGE_MAX