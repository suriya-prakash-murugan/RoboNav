from prometheus_client import CollectorRegistry

from robonav.geometry import Pose
from robonav.policies.reactive import ReactivePolicy
from robonav.runtime.control_loop import ControlLoop
from robonav.runtime.sim_robot import SimRobot
from robonav.safety.supervisor import SafetySupervisor
from robonav.sim.scenario import Scenario
from robonav.sim.world import World
from robonav.telemetry.metrics import Metrics, TimedPolicy

EMPTY_ROOM = Scenario(World(), Pose(1, 2.5, 0), 4, 2.5)


def drive():
    registry = CollectorRegistry()
    metrics = Metrics(registry)
    policy = TimedPolicy(ReactivePolicy(), metrics)
    supervisor = SafetySupervisor()
    loop = ControlLoop(SimRobot(EMPTY_ROOM), policy, supervisor, metrics)
    return registry, loop, supervisor


def test_a_successful_drive_is_counted():
    registry, loop, _ = drive()
    loop.drive_to(4, 2.5)
    value = registry.get_sample_value
    assert value("robonav_missions_total", {"outcome": "goal reached"}) == 1
    assert value("robonav_state", {"state": "goal reached"}) == 1
    assert value("robonav_state", {"state": "navigating"}) == 0
    assert value("robonav_speed", {"kind": "measured"}) > 0.2
    assert value("robonav_policy_seconds_count") > 100


def test_interventions_are_counted_by_reason():
    registry, loop, supervisor = drive()
    supervisor.press_emergency_stop()
    loop.drive_to(4, 2.5, max_seconds=1)
    count = registry.get_sample_value("robonav_interventions_total", {"reason": "emergency stop"})
    assert count >= 10