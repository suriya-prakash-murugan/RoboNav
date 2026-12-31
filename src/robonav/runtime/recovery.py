"""Gets a blocked robot moving again: turn to the most open direction and drive there."""
import math

from robonav.geometry import wrap_angle
from robonav.perception.observation import clean_scan, sector_minimums
from robonav.policies.reactive import SECTOR_ANGLES, ReactivePolicy
from robonav.robot_spec import MAX_ANGULAR, MAX_LINEAR
from robonav.runtime.robot import SensorData

ENOUGH_SPACE = 1.5                 # metres; more than this counts as equally good
TRIED_ALREADY = math.radians(50)   # directions this close to an old one count as tried
FACING_IT = 0.8                    # radians; turn on the spot until the error is smaller


class Recovery:
    def __init__(self):
        self.free_distance = ReactivePolicy().free_distance
        self.reset()

    def reset(self) -> None:
        self.tried = []            # room directions we already tried in this mission
        self.blocked_since = None

    def command(self, data: SensorData, blocked_since: float) -> tuple[float, float]:
        if blocked_since != self.blocked_since:  # blocked again: choose a new way out
            self.blocked_since = blocked_since
            self.tried.append(self._choose_direction(data))

        error = wrap_angle(self.tried[-1] - data.pose.theta)
        v = MAX_LINEAR * math.cos(error) if abs(error) < FACING_IT else 0.0
        omega = max(-MAX_ANGULAR, min(MAX_ANGULAR, 2.0 * error))
        return v, omega

    def _choose_direction(self, data: SensorData) -> float:
        ranges = sector_minimums(clean_scan(data.scan))

        def score(angle: float) -> float:
            space = min(self.free_distance(ranges, angle), ENOUGH_SPACE)
            heading = data.pose.theta + angle
            tried = any(abs(wrap_angle(heading - t)) < TRIED_ALREADY for t in self.tried)
            return space - ENOUGH_SPACE if tried else space

        best = max(SECTOR_ANGLES, key=score)
        return wrap_angle(data.pose.theta + float(best))