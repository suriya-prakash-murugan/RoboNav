import pytest

from robonav.sim.world import Circle, World


def test_clearance_in_centre_of_empty_room():
    assert World().clearance(2.5, 2.5) == pytest.approx(2.37)


def test_clearance_near_left_wall():
    assert World().clearance(0.3, 2.5) == pytest.approx(0.17)


def test_clearance_near_obstacle():
    world = World(obstacles=(Circle(3.0, 2.5, 0.2),))
    assert world.clearance(2.5, 2.5) == pytest.approx(0.17)

def test_collision_when_circles_overlap():
    world = World(obstacles=(Circle(3.0, 2.5, 0.2),))
    assert world.in_collision(2.7, 2.5)
    assert not world.in_collision(2.5, 2.5)

def test_my_clearance_example():
    world = World(obstacles=(Circle(1.6, 1.8, 0.3),))
    assert world.clearance(1, 1) == pytest.approx(0.57)