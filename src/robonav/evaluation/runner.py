"""Drives a policy through a list of rooms and scores it."""
import math
import time
from dataclasses import dataclass

import numpy as np

from robonav.envs.navigation_env import DT, GOAL_TOLERANCE, NavigationEnv
from robonav.policies.base import Policy
from robonav.sim.scenario import Scenario


@dataclass(frozen=True)
class EpisodeResult:
    outcome: str            # "success", "collision" or "timeout"
    seconds: float
    path_length: float      # metres actually driven
    path_efficiency: float  # 1.0 = perfectly straight
    min_clearance: float    # closest call, in metres
    action_change: float    # average change per step; lower = smoother
    latencies_ms: tuple[float, ...]


def run_episode(policy: Policy, scenario: Scenario) -> EpisodeResult:
    env = NavigationEnv()
    obs, _ = env.reset(options={"scenario": scenario})
    policy.reset()
    path_length, min_clearance = 0.0, math.inf
    changes, latencies = [], []
    prev_action, prev_pose = env.prev_action, env.pose
    done = False

    while not done:
        started = time.perf_counter()
        action = policy.predict(obs)
        latencies.append((time.perf_counter() - started) * 1000)

        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        path_length += math.hypot(env.pose.x - prev_pose.x, env.pose.y - prev_pose.y)
        min_clearance = min(min_clearance, info["clearance"])
        changes.append(float(np.linalg.norm(action - prev_action)))
        prev_action, prev_pose = action, env.pose

    if info["is_success"]:
        outcome = "success"
    elif info["collided"]:
        outcome = "collision"
    else:
        outcome = "timeout"

    straight = math.hypot(
        scenario.goal_x - scenario.start.x, scenario.goal_y - scenario.start.y
    ) - GOAL_TOLERANCE
    return EpisodeResult(
        outcome=outcome,
        seconds=env.steps * DT,
        path_length=path_length,
        path_efficiency=min(straight / path_length, 1.0) if path_length > 0 else 0.0,
        min_clearance=min_clearance,
        action_change=float(np.mean(changes)),
        latencies_ms=tuple(latencies),
    )


def summarize(results: list[EpisodeResult]) -> dict[str, float]:
    count = len(results)
    wins = [r for r in results if r.outcome == "success"]
    latencies = [ms for r in results for ms in r.latencies_ms]

    def rate(outcome: str) -> float:
        return sum(r.outcome == outcome for r in results) / count

    def win_mean(field: str) -> float:
        return float(np.mean([getattr(r, field) for r in wins])) if wins else math.nan

    return {
        "episodes": count,
        "success_rate": rate("success"),
        "collision_rate": rate("collision"),
        "timeout_rate": rate("timeout"),
        "time_to_goal_s": win_mean("seconds"),
        "path_length_m": win_mean("path_length"),
        "path_efficiency": win_mean("path_efficiency"),
        "min_clearance_m": win_mean("min_clearance"),
        "action_change": float(np.mean([r.action_change for r in results])),
        "latency_p50_ms": float(np.percentile(latencies, 50)),
        "latency_p99_ms": float(np.percentile(latencies, 99)),
    }