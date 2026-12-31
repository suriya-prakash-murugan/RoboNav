"""The final exam: three systems, four conditions, every room of a split.

uv run python scripts/final_benchmark.py                  practice, on the validation rooms
uv run python scripts/final_benchmark.py --split test     the real exam, only once!
"""
import argparse
import csv
import math
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import torch

from robonav.evaluation.conditions import (
    CONDITIONS,
    NoSupervisor,
    load_rooms,
    make_robot,
)
from robonav.policies.reactive import ReactivePolicy
from robonav.policies.sb3_policy import SB3Policy
from robonav.registry.models import ModelRegistry
from robonav.runtime.control_loop import ControlLoop
from robonav.safety.supervisor import SafetySupervisor

SYSTEMS = {
    "champion": (True, SafetySupervisor),
    "champion, no supervisor": (True, NoSupervisor),
    "reactive": (False, SafetySupervisor),
}


def drive_all(job: tuple[str, str, str, str]) -> list[dict]:
    """One system in one condition. Runs in its own process."""
    system, condition, split, champion = job
    torch.set_num_threads(1)
    is_champion, supervisor = SYSTEMS[system]
    policy = SB3Policy(champion) if is_champion else ReactivePolicy()
    rows = []
    for i, room in enumerate(load_rooms(condition, split)):
        robot = make_robot(condition, room, seed=i)
        result = ControlLoop(robot, policy, supervisor()).drive_to(room.goal_x, room.goal_y)
        rows.append({
            "system": system, "condition": condition, "room": i,
            "outcome": "crash" if robot.crashed else
                       "success" if result.reached_goal else "failed",
            "seconds": round(result.seconds, 1),
            "interventions": sum(result.interventions.values()),
            "too_slow": result.interventions["policy too slow"],
        })
    return rows


def wilson(successes: int, n: int) -> tuple[float, float]:
    """The range that contains the true success rate, with 95% confidence."""
    z = 1.96
    p = successes / n
    middle = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return middle - half, middle + half


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()

    path = Path(f"runs/benchmark/{args.split}.csv")
    if args.split == "test" and path.exists():
        raise SystemExit(f"The exam was already taken, see {path}")

    champion = str(ModelRegistry().champion_path())
    jobs = [(s, c, args.split, champion) for c in CONDITIONS for s in SYSTEMS]
    rows = []
    print(f"{'condition':10}{'system':25}{'success':>8}{'95% range':>12}"
          f"{'crash':>7}{'failed':>8}{'time':>8}")
    with ProcessPoolExecutor(args.workers) as pool:
        for job, result in zip(jobs, pool.map(drive_all, jobs), strict=True):
            rows += result
            count, n = Counter(r["outcome"] for r in result), len(result)
            low, high = wilson(count["success"], n)
            seconds = [r["seconds"] for r in result if r["outcome"] == "success"]
            print(f"{job[1]:10}{job[0]:25}{count['success'] / n:8.1%}"
                  f"{f'{low:.0%}-{high:.0%}':>12}{count['crash']:7}{count['failed']:8}"
                  f"{mean(seconds) if seconds else math.nan:6.1f} s", flush=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}. Steps with a policy that was too slow: "
          f"{sum(r['too_slow'] for r in rows)}")


if __name__ == "__main__":  # needed, because every worker process imports this file
    main()