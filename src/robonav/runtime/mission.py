"""Decides what the robot is doing right now: driving, waiting, stopped or finished."""
import math
from collections import deque
from dataclasses import dataclass
from enum import Enum

from robonav.envs.navigation_env import GOAL_TOLERANCE
from robonav.geometry import Pose

STUCK_SECONDS = 5.0
STUCK_DISTANCE = 0.05   # moved less than this in STUCK_SECONDS: blocked
RECOVERY_SECONDS = 5.0  # how long to look for a way out
MAX_RETRIES = 3
HEALTHY_SECONDS = 1.0   # how long all must be well before driving on

# With these reasons the robot may keep driving. Any other reason is a safety stop.
HARMLESS = {"", "too close", "over the limit", "old scan"}


class State(Enum):
    IDLE = "idle"
    NAVIGATING = "navigating"
    BLOCKED = "blocked"
    SAFETY_STOP = "safety stop"
    GOAL_REACHED = "goal reached"
    FAILED = "failed"


@dataclass(frozen=True)
class Event:
    time: float
    state: State   # the new state
    reason: str


class Mission:
    def __init__(self, goal_x: float, goal_y: float, now: float, max_seconds: float = 60.0):
        self.goal_x = goal_x
        self.goal_y = goal_y
        self.gives_up_at = now + max_seconds
        self.state = State.IDLE
        self.since = now         # when the current state began
        self.last_problem = now  # when the last safety problem was seen
        self.retries = 0
        self.trail = deque()     # where the robot was in the last few seconds
        self.events: list[Event] = []

    @property
    def finished(self) -> bool:
        return self.state in (State.GOAL_REACHED, State.FAILED)

    def update(self, now: float, pose: Pose, reason: str) -> State:
        """Called once per control step with the supervisor's reason."""
        if self.finished:
            return self.state

        # These rules apply in every state
        safe = reason in HARMLESS
        if not safe:
            self.last_problem = now
        if now >= self.gives_up_at - 1e-9:
            self._change(State.FAILED, now, "out of time")
        elif not safe and self.state not in (State.IDLE, State.SAFETY_STOP):
            self._change(State.SAFETY_STOP, now, reason)

        # These depend on the state we are in
        elif self.state is State.IDLE:
            if safe:
                self._change(State.NAVIGATING, now, "sensors and policy are ready")

        elif self.state is State.NAVIGATING:
            if math.hypot(self.goal_x - pose.x, self.goal_y - pose.y) <= GOAL_TOLERANCE:
                self._change(State.GOAL_REACHED, now, "arrived")
            elif self._is_stuck(now, pose):
                self._change(State.BLOCKED, now, "not getting anywhere")

        elif self.state is State.BLOCKED:
            if self.retries >= MAX_RETRIES:
                self._change(State.FAILED, now, f"still blocked after {MAX_RETRIES} retries")
            elif now - self.since >= RECOVERY_SECONDS - 1e-9:
                self.retries += 1
                self._change(State.NAVIGATING, now, f"retry {self.retries}")

        elif (
            self.state is State.SAFETY_STOP
            and now - self.last_problem >= HEALTHY_SECONDS - 1e-9
        ):
            self._change(State.NAVIGATING, now, "healthy again")
        return self.state

    def _change(self, state: State, now: float, reason: str) -> None:
        self.state = state
        self.since = now
        self.trail.clear()
        self.events.append(Event(now, state, reason))

    def _is_stuck(self, now: float, pose: Pose) -> bool:
        self.trail.append((now, pose.x, pose.y))
        then, x, y = self.trail[0]
        if now - then < STUCK_SECONDS - 1e-9:
            return False
        self.trail.popleft()
        return math.hypot(pose.x - x, pose.y - y) < STUCK_DISTANCE