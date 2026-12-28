"""Shared geometry, used by both the simulator and the real robot."""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Pose:
    x: float      # metres
    y: float      # metres
    theta: float  # heading in radians; 0 = +x axis, positive = left


@dataclass(frozen=True)
class RelativeGoal:
    forward: float  # metres ahead of the robot (negative = behind)
    left: float     # metres to its left (negative = right)

    @property
    def distance(self) -> float:
        return math.hypot(self.forward, self.left)

    @property
    def bearing(self) -> float:
        """Angle to turn to face the goal; positive = left."""
        return math.atan2(self.left, self.forward)


def wrap_angle(angle: float) -> float:
    """Return the same angle expressed between -pi and pi."""
    return math.atan2(math.sin(angle), math.cos(angle))


def goal_in_robot_frame(pose: Pose, goal_x: float, goal_y: float) -> RelativeGoal:
    dx = goal_x - pose.x
    dy = goal_y - pose.y
    cos_t, sin_t = math.cos(pose.theta), math.sin(pose.theta)
    return RelativeGoal(
        forward=cos_t * dx + sin_t * dy,
        left=-sin_t * dx + cos_t * dy,
    )