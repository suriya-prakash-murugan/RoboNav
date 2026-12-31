"""Rooms and robots that are harder than the ones in training."""
import math

import numpy as np

from robonav.evaluation.splits import load_split
from robonav.geometry import Pose
from robonav.robot_spec import RANGE_MAX
from robonav.runtime.sim_robot import SimRobot
from robonav.safety.supervisor import Decision, SafetySupervisor
from robonav.sim.scenario import START_MARGIN, Scenario, is_solvable
from robonav.sim.world import Circle, World

CONDITIONS = ("normal", "noisy", "crowded", "doorway")
FIRST_SEED = {"validation": 30_000, "test": 40_000}
CROWDED = 12          # obstacles; training rooms have 4 to 8
DOOR_WIDTH = 0.9      # metres
RANGE_NOISE = 0.01    # metres, typical error of one LiDAR beam
LOST_BEAMS = 0.02     # share of beams that return nothing


class NoSupervisor(SafetySupervisor):
    """Lets every command through. Simulation only!"""

    def check(self, v, omega, data, now):
        return Decision(v, omega)


class WatchedRobot(SimRobot):
    """Remembers whether it ever touched anything."""

    crashed = False

    def _tick(self):
        if not self.crashed:  # a crashed robot stays where it is
            super()._tick()
            self.crashed = self.clearance <= 0
        else:
            self.ticks += 1


class NoisyRobot(WatchedRobot):
    """Its LiDAR is a bit wrong and loses some beams, like a real one."""

    def __init__(self, scenario: Scenario, seed: int):
        self.rng = np.random.default_rng(seed)
        super().__init__(scenario)

    def _measure(self):
        super()._measure()
        hit = self.scan < RANGE_MAX
        noise = self.rng.normal(0.0, RANGE_NOISE, self.scan.shape)
        self.scan = np.where(hit, np.maximum(self.scan + noise, 0.0), self.scan)
        self.scan[self.rng.random(self.scan.shape) < LOST_BEAMS] = 0.0


def load_rooms(condition: str, split: str) -> list[Scenario]:
    rooms = load_split(split)
    if condition in ("normal", "noisy"):
        return rooms
    make = {"crowded": lambda i, rng: crowded_room(rooms[i], rng),
            "doorway": lambda i, rng: doorway_room(rng)}[condition]
    first = FIRST_SEED[split]
    return [make(i, np.random.default_rng(first + i)) for i in range(len(rooms))]


def crowded_room(room: Scenario, rng: np.random.Generator) -> Scenario:
    """Adds small obstacles to a room for as long as a safe route remains."""
    obstacles = room.world.obstacles
    for _ in range(1000):
        if len(obstacles) == CROWDED:
            break
        extra = Circle(rng.uniform(0.5, 4.5), rng.uniform(0.5, 4.5), rng.uniform(0.10, 0.20))
        world = World(obstacles=(*obstacles, extra))
        if (world.clearance(room.start.x, room.start.y) >= START_MARGIN
                and world.clearance(room.goal_x, room.goal_y) >= START_MARGIN
                and is_solvable(world, room.start, room.goal_x, room.goal_y)):
            obstacles = world.obstacles
    return Scenario(World(obstacles=obstacles), room.start, room.goal_x, room.goal_y)


def doorway_room(rng: np.random.Generator) -> Scenario:
    """A wall of round posts with one door. The goal is on the other side."""
    door, post = rng.uniform(1.0, 4.0), 0.15
    ys = [*np.arange(door - DOOR_WIDTH / 2 - post, -post, -0.2),
          *np.arange(door + DOOR_WIDTH / 2 + post, 5 + post, 0.2)]
    world = World(obstacles=tuple(Circle(2.5, float(y), post) for y in ys))
    start = Pose(rng.uniform(0.5, 1.5), rng.uniform(0.5, 4.5), rng.uniform(-math.pi, math.pi))
    return Scenario(world, start, rng.uniform(3.5, 4.5), rng.uniform(0.5, 4.5))


def make_robot(condition: str, room: Scenario, seed: int) -> WatchedRobot:
    return NoisyRobot(room, seed) if condition == "noisy" else WatchedRobot(room)