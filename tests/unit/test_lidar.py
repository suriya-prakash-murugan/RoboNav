import math

import numpy as np
import pytest

from robonav.geometry import Pose
from robonav.sim.lidar import BEAM_ANGLES, Lidar, cast_ray, scan
from robonav.sim.world import Circle, World


def test_beam_hits_circle_head_on():
    world = World(obstacles=(Circle(3.0, 2.5, 0.5),))
    assert cast_ray(Pose(1, 2.5, 0), world) == pytest.approx(1.5)


def test_beam_hits_circle_off_centre():
    world = World(obstacles=(Circle(3.0, 2.8, 0.5),))
    assert cast_ray(Pose(1, 2.5, 0), world) == pytest.approx(1.6)


def test_beam_misses_and_returns_max_range():
    world = World(obstacles=(Circle(3.0, 3.1, 0.5),))
    assert cast_ray(Pose(1, 2.5, 0), world) == pytest.approx(3.5)


def test_beam_ignores_obstacle_behind():
    world = World(obstacles=(Circle(1.0, 2.5, 0.3),))
    assert cast_ray(Pose(2.5, 2.5, 0), world) == pytest.approx(2.5)


def test_beam_hits_wall_at_45_degrees():
    assert cast_ray(Pose(3, 3, math.pi / 4), World()) == pytest.approx(2 * math.sqrt(2))

def test_scan_directions():
    s = scan(Pose(2.0, 1.5, 0), World())
    assert (s[0], s[90], s[180], s[270]) == pytest.approx((3.0, 3.5, 2.0, 1.5))


def test_scan_turns_with_the_robot():
    s = scan(Pose(2.0, 1.5, math.pi / 2), World())
    assert (s[0], s[90], s[180], s[270]) == pytest.approx((3.5, 2.0, 1.5, 3.0))


def test_fast_scan_matches_single_beams():
    world = World(obstacles=(Circle(3.5, 2.5, 0.4), Circle(1, 3, 0.3), Circle(2, 0.6, 0.2)))
    slow = [cast_ray(Pose(2.2, 1.7, 0.7 + a), world) for a in BEAM_ANGLES]
    np.testing.assert_allclose(scan(Pose(2.2, 1.7, 0.7), world), slow, atol=1e-6)


def test_lidar_reuses_each_scan_for_two_reads():
    lidar = Lidar()
    first = lidar.read(Pose(2.0, 1.5, 0), World())
    second = lidar.read(Pose(3.0, 1.5, 0), World())
    third = lidar.read(Pose(3.0, 1.5, 0), World())
    assert second[0] == pytest.approx(first[0])   # moved, but still the old scan
    assert third[0] == pytest.approx(2.032)         # fresh scan

def test_lidar_sits_behind_the_robot_centre():
    s = Lidar().read(Pose(2.0, 1.5, math.pi / 2), World())  # facing north
    assert s[180] == pytest.approx(1.468)  # the wall behind is 3.2 cm closer


