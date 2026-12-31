"""Drives through random rooms in real time and publishes metrics.

uv run python scripts/live.py                      then open http://localhost:8000
uv run python scripts/live.py --speed 5 --faults   faster, and the LiDAR sometimes fails
"""
import argparse
import time

import numpy as np
from prometheus_client import start_http_server

from robonav.policies.sb3_policy import SB3Policy
from robonav.registry.models import ModelRegistry
from robonav.runtime.control_loop import ControlLoop
from robonav.runtime.sim_robot import SimRobot
from robonav.safety.supervisor import SafetySupervisor
from robonav.sim.scenario import random_scenario
from robonav.telemetry.metrics import Metrics, TimedPolicy


class LiveRobot(SimRobot):
    """Runs at the speed of a real clock. Its LiDAR can freeze for 2 seconds."""

    def __init__(self, scenario, speed, freezes_at):
        self.speed = speed
        self.freezes_at = freezes_at
        super().__init__(scenario)

    def wait(self, seconds):
        time.sleep(seconds / self.speed)
        super().wait(seconds)

    def _measure(self):
        if not self.freezes_at < self.now() < self.freezes_at + 2.0:
            super()._measure()


parser = argparse.ArgumentParser()
parser.add_argument("--speed", type=float, default=1.0, help="5 = five times real time")
parser.add_argument("--faults", action="store_true", help="freeze the LiDAR in some rooms")
parser.add_argument("--model", help="a model file; without it, the champion drives")
args = parser.parse_args()

metrics = Metrics()
model = args.model or ModelRegistry().champion_path()
policy = TimedPolicy(SB3Policy(model), metrics)
start_http_server(8000, addr="127.0.0.1")
print("Metrics on http://localhost:8000 - press Ctrl+C to stop", flush=True)

rng = np.random.default_rng()
try:
    while True:
        room = random_scenario(rng)
        breaks = args.faults and rng.random() < 0.3
        robot = LiveRobot(room, args.speed, freezes_at=3.0 if breaks else float("inf"))
        loop = ControlLoop(robot, policy, SafetySupervisor(), metrics)
        result = loop.drive_to(room.goal_x, room.goal_y)
        last = result.events[-1]
        print(f"{result.state.value:13} after {result.seconds:4.1f} s, {last.reason}"
              f"{'  (LiDAR froze)' if breaks else ''}", flush=True)
except KeyboardInterrupt:
    print("\nStopped", flush=True)