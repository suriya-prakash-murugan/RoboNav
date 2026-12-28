"""Random rooms with a start and a goal that can be reached."""
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from robonav.geometry import Pose
from robonav.sim.world import Circle, World

GRID = 0.1             # metres between grid points
ROUTE_MARGIN = 0.10    # free space needed along the route
START_MARGIN = 0.30    # free space around the start and the goal
MIN_GOAL_DISTANCE = 1.5
MAX_TRIES = 1000


@dataclass(frozen=True)
class Scenario:
    world: World
    start: Pose
    goal_x: float
    goal_y: float


def is_solvable(world: World, start: Pose, goal_x: float, goal_y: float) -> bool:
    """Spread out from the start; True if we reach the goal."""
    first = (round(start.x / GRID), round(start.y / GRID))
    goal = (round(goal_x / GRID), round(goal_y / GRID))
    queue = deque([first])
    seen = {first}
    while queue:
        cx, cy = queue.popleft()
        if (cx, cy) == goal:
            return True
        for point in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
            if point in seen:
                continue
            seen.add(point)
            if world.clearance(point[0] * GRID, point[1] * GRID) >= ROUTE_MARGIN:
                queue.append(point)
    return False


def random_scenario(rng: np.random.Generator) -> Scenario:
    """Keep generating rooms until one passes every check."""
    for _ in range(MAX_TRIES):
        obstacles = tuple(
            Circle(rng.uniform(0.5, 4.5), rng.uniform(0.5, 4.5), rng.uniform(0.15, 0.35))
            for _ in range(rng.integers(4, 9))  # 4 to 8 obstacles
        )
        world = World(obstacles=obstacles)
        start = Pose(rng.uniform(0, 5), rng.uniform(0, 5), rng.uniform(-math.pi, math.pi))
        goal_x, goal_y = rng.uniform(0, 5), rng.uniform(0, 5)

        if world.clearance(start.x, start.y) < START_MARGIN:
            continue
        if world.clearance(goal_x, goal_y) < START_MARGIN:
            continue
        if math.hypot(goal_x - start.x, goal_y - start.y) < MIN_GOAL_DISTANCE:
            continue
        if is_solvable(world, start, goal_x, goal_y):
            return Scenario(world, start, goal_x, goal_y)
    raise RuntimeError("could not generate a solvable room")