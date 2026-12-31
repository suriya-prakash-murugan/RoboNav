"""Turns sensor data into the 31 numbers the policy sees."""
import math

import numpy as np

from robonav.geometry import RelativeGoal
from robonav.robot_spec import MAX_ANGULAR, MAX_LINEAR, RANGE_MAX

NUM_BEAMS = 360
NUM_SECTORS = 24
BEAMS_PER_SECTOR = NUM_BEAMS // NUM_SECTORS  # 15
GOAL_DISTANCE_SCALE = 7.0  # about the diagonal of the room
OBS_SIZE = NUM_SECTORS + 3 + 2 + 2


class InvalidScan(ValueError):
    """The scan can't be trusted; the robot should stop."""


def clean_scan(scan: np.ndarray) -> np.ndarray:
    scan = np.asarray(scan, dtype=float)
    if scan.shape != (NUM_BEAMS,):
        raise InvalidScan(f"expected {NUM_BEAMS} beams, got shape {scan.shape}")
    if np.isnan(scan).any() or (scan < 0).any():
        raise InvalidScan("scan contains NaN or negative values")
    no_return = np.isinf(scan) | (scan == 0.0)
    return np.minimum(np.where(no_return, RANGE_MAX, scan), RANGE_MAX)


def sector_minimums(scan: np.ndarray) -> np.ndarray:
    """Nearest hit in each 15-degree slice; slice 0 is centred on the front."""
    centred = np.roll(scan, BEAMS_PER_SECTOR // 2)
    return centred.reshape(NUM_SECTORS, BEAMS_PER_SECTOR).min(axis=1)


def build_observation(
    scan: np.ndarray,
    goal: RelativeGoal,
    v: float,
    omega: float,
    prev_action: np.ndarray,
) -> np.ndarray:
    obs = np.concatenate([
        sector_minimums(clean_scan(scan)) / RANGE_MAX,          # 0-23
        [goal.distance / GOAL_DISTANCE_SCALE],                  # 24
        [math.sin(goal.bearing), math.cos(goal.bearing)],       # 25-26
        [v / MAX_LINEAR, omega / MAX_ANGULAR],                  # 27-28
        prev_action,                                            # 29-30
    ])
    if not np.isfinite(obs).all():
        raise InvalidScan("observation contains NaN or infinity")
    return np.clip(obs, -1.0, 1.0).astype(np.float32)
    