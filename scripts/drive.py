"""Drive the 100 validation rooms through the full runtime.

uv run python scripts/drive.py                          the champion
uv run python scripts/drive.py --policy reactive
uv run python scripts/drive.py --no-supervisor          for comparison only
"""
import argparse
from collections import Counter

from robonav.evaluation.splits import load_split
from robonav.policies.random_policy import RandomPolicy
from robonav.policies.reactive import ReactivePolicy
from robonav.policies.sb3_policy import SB3Policy
from robonav.registry.models import ModelRegistry
from robonav.runtime.control_loop import ControlLoop
from robonav.runtime.sim_robot import SimRobot
from robonav.safety.supervisor import Decision, SafetySupervisor
from robonav.runtime.recorder import Recorder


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


parser = argparse.ArgumentParser()
parser.add_argument("--policy", choices=["champion", "reactive", "random"], default="champion")
parser.add_argument("--no-supervisor", action="store_true")
parser.add_argument("--room", type=int, help="drive only this room and record it")
args = parser.parse_args()

if args.policy == "champion":
    policy = SB3Policy(ModelRegistry().champion_path())
else:
    policy = {"reactive": ReactivePolicy, "random": RandomPolicy}[args.policy]()
supervisor = NoSupervisor() if args.no_supervisor else SafetySupervisor()

if args.room is not None:
    room = load_split("validation")[args.room]
    path = f"runs/drives/room_{args.room}.jsonl"
    recorder = Recorder(path)
    loop = ControlLoop(SimRobot(room), policy, supervisor, recorder)
    result = loop.drive_to(room.goal_x, room.goal_y)
    recorder.close()
    for event in result.events:
        print(f"{event.time:5.1f} s  {event.state.value:13} {event.reason}")
    raise SystemExit(f"Saved {path}")

outcomes, interventions, failed = Counter(), Counter(), []
for i, room in enumerate(load_split("validation")):
    robot = WatchedRobot(room)
    result = ControlLoop(robot, policy, supervisor).drive_to(room.goal_x, room.goal_y)
    outcome = "crash" if robot.crashed else "success" if result.reached_goal else "failed"
    outcomes[outcome] += 1
    interventions += result.interventions
    if outcome != "success":
        failed.append(i)
        last = result.events[-1]
        print(f"room {i}: {outcome} after {last.time:.1f} s, {last.reason}")

print(f"{args.policy}, supervisor {'OFF' if args.no_supervisor else 'on'}, 100 rooms")
for name in ("success", "crash", "failed"):
    print(f"{name:8}{outcomes[name]:4}")
print(f"supervisor changed a command: {dict(interventions)}")
if len(failed) <= 20:
    print(f"failed in rooms: {failed}")