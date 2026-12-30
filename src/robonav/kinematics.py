"""Differential-drive motion model."""
"""Differential-drive motion model."""
import math

from robonav.geometry import Pose, wrap_angle

OMEGA_EPS = 1e-6  # below this turn rate (rad/s), treat motion as straight

def step_pose(pose: Pose, v: float, omega: float, dt: float) -> Pose:
    """Move the robot for dt seconds at constant v (m/s) and omega (rad/s)."""
    theta_new = pose.theta + omega * dt

    if abs(omega) < OMEGA_EPS:
        x = pose.x + v * dt * math.cos(pose.theta)
        y = pose.y + v * dt * math.sin(pose.theta)
    else:
        radius = v / omega
        x = pose.x + radius * (math.sin(theta_new) - math.sin(pose.theta))
        y = pose.y - radius * (math.cos(theta_new) - math.cos(pose.theta))

    return Pose(x, y, wrap_angle(theta_new))

def limit_change(current: float, target: float, max_change: float) -> float:
    """Move from current towards target, but by no more than max_change."""
    return current + max(-max_change, min(max_change, target - current))