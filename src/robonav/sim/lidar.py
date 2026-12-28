"""Simulated LiDAR."""
import math

import numpy as np

from robonav.geometry import Pose, goal_in_robot_frame
from robonav.robot_spec import LIDAR_OFFSET_X, RANGE_MAX
from robonav.sim.world import Circle, World

EPS = 1e-9
NUM_BEAMS = 360
BEAM_ANGLES = np.arange(NUM_BEAMS) * (2 * math.pi / NUM_BEAMS)  # 0 = front, then left


def ray_to_circle(ray: Pose, circle: Circle) -> float:
    """Distance along the ray to the circle, or infinity if it misses."""
    centre = goal_in_robot_frame(ray, circle.x, circle.y)
    if centre.forward <= 0 or abs(centre.left) >= circle.radius:
        return math.inf
    return centre.forward - math.sqrt(circle.radius**2 - centre.left**2)


def ray_to_walls(ray: Pose, size: float) -> float:
    """Distance along the ray to the first wall."""
    ux, uy = math.cos(ray.theta), math.sin(ray.theta)
    hits = []
    if ux > EPS:
        hits.append((size - ray.x) / ux)   # right wall
    elif ux < -EPS:
        hits.append(-ray.x / ux)           # left wall
    if uy > EPS:
        hits.append((size - ray.y) / uy)   # top wall
    elif uy < -EPS:
        hits.append(-ray.y / uy)           # bottom wall
    return min(hits)


def cast_ray(ray: Pose, world: World) -> float:
    """What one LiDAR beam measures: the nearest hit, up to RANGE_MAX."""
    nearest = ray_to_walls(ray, world.size)
    for circle in world.obstacles:
        nearest = min(nearest, ray_to_circle(ray, circle))
    return min(nearest, RANGE_MAX)

def _wall_distance(u: np.ndarray, position: float, size: float) -> np.ndarray:
    gap = np.where(u > 0, size - position, position)  # gap to the wall each beam faces
    return gap / np.maximum(np.abs(u), EPS)


def scan(pose: Pose, world: World) -> np.ndarray:
    """All 360 beams at once. Same math as cast_ray."""
    angles = pose.theta + BEAM_ANGLES
    ux, uy = np.cos(angles), np.sin(angles)

    ranges = np.minimum(
        _wall_distance(ux, pose.x, world.size),
        _wall_distance(uy, pose.y, world.size),
    )
    for c in world.obstacles:
        dx, dy = c.x - pose.x, c.y - pose.y
        forward = ux * dx + uy * dy
        left = -uy * dx + ux * dy
        hits = (forward > 0) & (np.abs(left) < c.radius)
        inside = np.maximum(c.radius**2 - left**2, 0.0)
        ranges = np.minimum(ranges, np.where(hits, forward - np.sqrt(inside), np.inf))

    return np.minimum(ranges, RANGE_MAX)

def sensor_pose(robot: Pose) -> Pose:
    """Where the LiDAR is when the robot's centre is at this pose."""
    return Pose(
        robot.x + LIDAR_OFFSET_X * math.cos(robot.theta),
        robot.y + LIDAR_OFFSET_X * math.sin(robot.theta),
        robot.theta,
    )

class Lidar:
    """A 5 Hz sensor read by a 10 Hz control loop: each scan is reused."""

    def __init__(self, hold_steps: int = 2):
        self.hold_steps = hold_steps
        self.reset()

    def reset(self) -> None:
        self._calls = 0
        self._last_scan = None

    def read(self, pose: Pose, world: World) -> np.ndarray:
        if self._calls % self.hold_steps == 0:
            self._last_scan = scan(sensor_pose(pose), world)
        self._calls += 1
        return self._last_scan