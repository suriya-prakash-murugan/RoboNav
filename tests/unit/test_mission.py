from robonav.geometry import Pose
from robonav.runtime.mission import Mission, State

START = Pose(1, 1, 0)


def run(mission, start, seconds, pose=START, reason=""):
    """Call update ten times a second and return the last state."""
    for i in range(round(seconds * 10)):
        mission.update(start + i / 10, pose, reason)
    return mission.state


def states(mission):
    return [event.state for event in mission.events]


def test_waits_in_idle_until_the_sensors_work():
    mission = Mission(4, 4, now=0)
    assert run(mission, 0, 1, reason="stale data") is State.IDLE
    assert mission.update(1.0, START, "") is State.NAVIGATING


def test_reaches_the_goal():
    mission = Mission(4, 4, now=0)
    mission.update(0.0, START, "")
    assert mission.update(0.1, Pose(3.9, 4, 0), "") is State.GOAL_REACHED
    assert mission.finished


def test_blocked_robot_retries_three_times_then_fails():
    mission = Mission(4, 4, now=0)
    assert run(mission, 0, 50) is State.FAILED
    assert states(mission).count(State.BLOCKED) == 4
    assert mission.events[-1].reason == "still blocked after 3 retries"
    assert mission.events[-1].time < 40


def test_moving_robot_is_not_blocked():
    mission = Mission(4, 4, now=0)
    for i in range(100):
        mission.update(i / 10, Pose(1 + i * 0.01, 1, 0), "too close")
    assert mission.state is State.NAVIGATING


def test_safety_stop_ends_after_one_healthy_second():
    mission = Mission(4, 4, now=0)
    mission.update(0.0, START, "")
    assert mission.update(0.1, START, "bad scan") is State.SAFETY_STOP
    assert mission.update(0.2, START, "bad scan") is State.SAFETY_STOP
    assert mission.update(1.1, START, "") is State.SAFETY_STOP  # only 0.9 s healthy
    assert mission.update(1.2, START, "") is State.NAVIGATING


def test_gives_up_when_time_runs_out():
    mission = Mission(4, 4, now=0, max_seconds=3)
    assert run(mission, 0, 3.1) is State.FAILED
    assert mission.events[-1].reason == "out of time"