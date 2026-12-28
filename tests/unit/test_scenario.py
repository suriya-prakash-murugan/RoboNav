import math

import numpy as np

from robonav.geometry import Pose
from robonav.sim.scenario import is_solvable, random_scenario
from robonav.sim.world import Circle, World


def test_same_seed_gives_same_room():
    a = random_scenario(np.random.default_rng(7))
    b = random_scenario(np.random.default_rng(7))
    c = random_scenario(np.random.default_rng(8))
    assert a == b
    assert a != c


def test_empty_room_is_solvable():
    assert is_solvable(World(), Pose(1, 1, 0), 4, 4)


def test_blocked_room_is_detected():
    barrier = tuple(Circle(2.5, i * 0.5, 0.3) for i in range(11))
    assert not is_solvable(World(obstacles=barrier), Pose(1, 2.5, 0), 4, 2.5)


def test_fifty_random_rooms_are_all_valid():
    rng = np.random.default_rng(0)
    for _ in range(50):
        s = random_scenario(rng)
        assert s.world.clearance(s.start.x, s.start.y) >= 0.30
        assert s.world.clearance(s.goal_x, s.goal_y) >= 0.30
        assert math.hypot(s.goal_x - s.start.x, s.goal_y - s.start.y) >= 1.5
        assert is_solvable(s.world, s.start, s.goal_x, s.goal_y)