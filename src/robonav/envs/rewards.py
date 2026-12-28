"""Reward for one simulation step, split into named terms."""
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RewardConfig:
    progress: float = 10.0
    goal: float = 20.0
    collision: float = 20.0
    proximity: float = 0.1
    proximity_range: float = 0.3  # metres
    time: float = 0.02
    smoothness: float = 0.05
    heading: float = 0.0          # off by default


def compute_reward(
    cfg: RewardConfig,
    *,
    prev_distance: float,
    distance: float,
    bearing: float,
    clearance: float,
    action: np.ndarray,
    prev_action: np.ndarray,
    reached_goal: bool,
    collided: bool,
) -> tuple[float, dict[str, float]]:
    closeness = 1 - max(clearance, 0.0) / cfg.proximity_range  # 1 = touching
    action_change = np.asarray(action) - np.asarray(prev_action)

    terms = {
        "progress": cfg.progress * (prev_distance - distance),
        "goal": cfg.goal if reached_goal else 0.0,
        "collision": -cfg.collision if collided else 0.0,
        "proximity": -cfg.proximity * max(closeness, 0.0),
        "time": -cfg.time,
        "smoothness": -cfg.smoothness * float(np.sum(action_change**2)),
        "heading": cfg.heading * math.cos(bearing),
    }
    return sum(terms.values()), terms