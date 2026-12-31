import numpy as np
import pytest

from robonav.evaluation.conditions import NoisyRobot, load_rooms
from robonav.geometry import Pose
from robonav.sim.scenario import Scenario, is_solvable
from robonav.sim.world import World


@pytest.mark.parametrize("condition", ["crowded", "doorway"])
def test_every_hard_room_can_be_solved_and_is_always_the_same(condition):
    rooms = load_rooms(condition, "validation")
    assert len(rooms) == 100
    assert all(is_solvable(r.world, r.start, r.goal_x, r.goal_y) for r in rooms)
    assert rooms == load_rooms(condition, "validation")


def test_crowded_rooms_have_more_obstacles():
    normal = load_rooms("normal", "validation")
    crowded = load_rooms("crowded", "validation")
    assert all(len(c.world.obstacles) > len(n.world.obstacles)
               for n, c in zip(normal, crowded, strict=True))


def test_noise_is_small_and_repeatable():
    room = Scenario(World(), Pose(2.5, 2.5, 0), 4, 2.5)
    scan, again = NoisyRobot(room, seed=1).scan, NoisyRobot(room, seed=1).scan
    assert np.array_equal(scan, again)
    assert 0 < np.mean(scan == 0.0) < 0.06          # about 2% lost beams
    assert scan[scan > 0].min() == pytest.approx(2.5, abs=0.06)