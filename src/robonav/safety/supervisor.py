"""The last check before a command reaches the robot. It never trusts the policy."""
import math
from dataclasses import dataclass
from threading import Event

import numpy as np

from robonav.geometry import Pose
from robonav.kinematics import limit_change, step_pose
from robonav.robot_spec import (
    DT,
    LIDAR_OFFSET_X,
    MAX_ANGULAR,
    MAX_ANGULAR_ACCEL,
    MAX_LINEAR,
    MAX_LINEAR_ACCEL,
    RANGE_MAX,
    ROBOT_RADIUS,
)
from robonav.runtime.robot import SensorData

NUM_BEAMS = 360
BEAM_ANGLES = np.arange(NUM_BEAMS) * (2 * math.pi / NUM_BEAMS)
MARGIN = 0.05        # metres that must stay free, even after braking
NORMAL_AGE = 0.2     # seconds; a 5 Hz scan is never older than this when all is well
MAX_AGE = 0.5        # older than this: stop
MAX_ZEROS = 0.5      # more than this share of 0.0 readings: the sensor is probably covered
SPEED_STEPS = (1.0, 0.75, 0.5, 0.25)
TURN_AWAY = 1.0      # rad/s, used when no forward speed is safe


@dataclass(frozen=True)
class Decision:
    v: float
    omega: float
    reason: str = ""  # empty = the command went through unchanged


class SafetySupervisor:
    def __init__(self):
        self._emergency = Event()

    def press_emergency_stop(self) -> None:
        self._emergency.set()

    def reset_emergency_stop(self) -> None:
        """Only a person should call this, after checking the robot."""
        self._emergency.clear()

    def check(self, v: float, omega: float, data: SensorData, now: float) -> Decision:
        if self._emergency.is_set():
            return Decision(0.0, 0.0, "emergency stop")
        
        problem = self._find_problem(v, omega, data, now)
        if problem:
            return Decision(0.0, 0.0, problem)

        # 1. Stay inside the robot's limits
        safe_v = min(max(v, 0.0), MAX_LINEAR)
        safe_omega = min(max(omega, -MAX_ANGULAR), MAX_ANGULAR)
        reason = "" if (safe_v, safe_omega) == (v, omega) else "over the limit"

        # 2. Slow down when the scan is older than normal
        age = now - data.scan_time
        if age > NORMAL_AGE + 1e-9:
            safe_v *= max(MAX_AGE - age, 0.0) / (MAX_AGE - NORMAL_AGE)
            reason = "old scan"

        # 3. Take the fastest speed that still leaves room to brake
        points = self._obstacle_points(data.scan)
        for step in SPEED_STEPS:
            if self._can_still_stop(safe_v * step, safe_omega, data, age, points):
                return Decision(safe_v * step, safe_omega, reason if step == 1.0 else "too close")

        # 4. No speed is safe: turn on the spot, away from the nearest thing ahead
        for turn in (self._turn_away(points, safe_omega), safe_omega):
            if self._can_still_stop(0.0, turn, data, age, points):
                return Decision(0.0, turn, "too close")
        return Decision(0.0, 0.0, "too close")

    def _find_problem(self, v, omega, data: SensorData, now: float) -> str:
        """Why nothing can be trusted right now; empty if all is well."""
        if not (math.isfinite(v) and math.isfinite(omega)):
            return "bad command"
        pose = data.pose
        if not all(map(math.isfinite, (pose.x, pose.y, pose.theta, data.v, data.omega))):
            return "bad odometry"
        for measured_at in (data.scan_time, data.odom_time):
            if not -1e-9 <= now - measured_at <= MAX_AGE + 1e-9:
                return "stale data"
        scan = np.asarray(data.scan, dtype=float)
        if scan.shape != (NUM_BEAMS,) or np.isnan(scan).any() or (scan < 0).any():
            return "bad scan"
        if np.mean(scan == 0.0) > MAX_ZEROS:
            return "blind sensor"
        return ""

    def _obstacle_points(self, scan: np.ndarray) -> np.ndarray:
        """Every LiDAR hit as (forward, left) from the robot's centre."""
        scan = np.asarray(scan, dtype=float)
        hit = (scan > 0) & (scan < RANGE_MAX)
        return np.column_stack([
            LIDAR_OFFSET_X + scan[hit] * np.cos(BEAM_ANGLES[hit]),
            scan[hit] * np.sin(BEAM_ANGLES[hit]),
        ])

    def _turn_away(self, points: np.ndarray, wanted: float) -> float:
        ahead = points[points[:, 0] > 0]
        if len(ahead) == 0:
            return wanted
        nearest = ahead[np.argmin(np.hypot(ahead[:, 0], ahead[:, 1]))]
        return -TURN_AWAY if nearest[1] > 0 else TURN_AWAY  # on the left -> turn right

    def _can_still_stop(self, v, omega, data: SensorData, age: float, points) -> bool:
        """Imagine: obey this command for one step, then brake. Do we stay clear?"""
        if len(points) == 0:
            return True

        def clearance(pose: Pose) -> float:
            gaps = np.hypot(points[:, 0] - pose.x, points[:, 1] - pose.y)
            return float(gaps.min()) - ROBOT_RADIUS

        # The robot has moved since the scan was taken, so catch up first
        pose = step_pose(Pose(0.0, 0.0, 0.0), data.v, data.omega, age)
        needed = min(MARGIN, clearance(pose) - 1e-6)  # already too close? don't get closer

        speed, turn = data.v, data.omega
        target_v, target_omega = v, omega
        while True:
            speed = limit_change(speed, target_v, MAX_LINEAR_ACCEL * DT)
            turn = limit_change(turn, target_omega, MAX_ANGULAR_ACCEL * DT)
            pose = step_pose(pose, speed, turn, DT)
            if clearance(pose) < needed:
                return False
            if speed == 0.0:
                return True
            target_v, target_omega = 0.0, 0.0  # from now on: brake