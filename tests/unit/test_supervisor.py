import math
from dataclasses import replace

import numpy as np
import pytest

from robonav.evaluation.splits import load_split
from robonav.geometry import Pose
from robonav.robot_spec import DT, MAX_ANGULAR, MAX_LINEAR
from robonav.runtime.robot import SensorData
from robonav.runtime.sim_robot import SimRobot
from robonav.safety.supervisor import SafetySupervisor

EMPTY = np.full(360, 3.5)
HEALTHY = SensorData(EMPTY, 10.0, Pose(1, 1, 0), 0.0, 0.0, 10.0)


def check(v=0.2, omega=0.5, now=10.0, **changes):
    return SafetySupervisor().check(v, omega, replace(HEALTHY, **changes), now)


def test_safe_command_is_not_changed():
    d = check()
    assert (d.v, d.omega, d.reason) == (0.2, 0.5, "")


def test_too_fast_is_limited():
    d = check(v=5.0, omega=-9.0)
    assert (d.v, d.omega, d.reason) == (MAX_LINEAR, -MAX_ANGULAR, "over the limit")


@pytest.mark.parametrize("beams, turn", [
    (slice(10, 40), -1.0),    # obstacle ahead on the left: turn right
    (slice(320, 350), 1.0),   # obstacle ahead on the right: turn left
])
def test_blocked_robot_turns_away_from_the_obstacle(beams, turn):
    scan = EMPTY.copy()
    scan[beams] = 0.21
    d = check(v=0.2, omega=0.0, scan=scan)
    assert (d.v, d.omega, d.reason) == (0.0, turn, "too close")


def test_old_scan_means_slower():
    d = check(v=0.2, omega=0.0, scan_time=9.65)  # 0.35 s old
    assert d.v == pytest.approx(0.1)
    assert d.reason == "old scan"


@pytest.mark.parametrize("changes, reason", [
    ({"v": math.nan}, "bad command"),
    ({"omega": math.inf}, "bad command"),
    ({"pose": Pose(math.nan, 0, 0)}, "bad odometry"),
    ({"scan_time": 9.4}, "stale data"),
    ({"odom_time": 9.4}, "stale data"),
    ({"scan": np.full(360, np.nan)}, "bad scan"),
    ({"scan": np.full(180, 3.5)}, "bad scan"),
    ({"scan": np.zeros(360)}, "blind sensor"),
])
def test_untrusted_data_stops_the_robot(changes, reason):
    d = check(**changes)
    assert (d.v, d.omega, d.reason) == (0.0, 0.0, reason)


@pytest.mark.parametrize("room", range(10))
def test_reckless_driver_never_crashes(room):
    robot = SimRobot(load_split("validation")[room])
    supervisor, rng = SafetySupervisor(), np.random.default_rng(room)
    for step in range(300):
        if step % 20 == 0:
            omega = rng.uniform(-1.0, 1.0)
        d = supervisor.check(MAX_LINEAR, omega, robot.read(), robot.now())
        robot.send(d.v, d.omega)
        robot.wait(DT)
        assert robot.clearance > 0

def test_emergency_stop_stays_on_until_reset():
    supervisor = SafetySupervisor()
    supervisor.press_emergency_stop()
    for _ in range(3):
        d = supervisor.check(0.2, 0.0, HEALTHY, 10.0)
        assert (d.v, d.omega, d.reason) == (0.0, 0.0, "emergency stop")
    supervisor.reset_emergency_stop()
    assert supervisor.check(0.2, 0.0, HEALTHY, 10.0).v == 0.2