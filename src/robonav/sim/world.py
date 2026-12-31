"""The room: four walls and circular obstacles."""
import math
from dataclasses import dataclass

from robonav.robot_spec import ROBOT_RADIUS


@dataclass(frozen=True)
class Circle:
    x: float
    y: float
    radius: float


@dataclass(frozen=True)
class World:
    size: float = 5.0                   # square room from (0, 0) to (size, size)
    obstacles: tuple[Circle, ...] = ()

    def clearance(self, x: float, y: float) -> float:
        """Free space between the robot's edge and the nearest thing."""
        distances = [x, self.size - x, y, self.size - y]  # the four walls
        for o in self.obstacles:
            distances.append(math.hypot(x - o.x, y - o.y) - o.radius)
        return min(distances) - ROBOT_RADIUS

    def in_collision(self, x: float, y: float) -> bool:
        return self.clearance(x, y) <= 0