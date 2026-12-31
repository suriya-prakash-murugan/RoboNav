"""Numbers about the running robot that Prometheus can collect."""
import time

import numpy as np
from prometheus_client import REGISTRY, CollectorRegistry, Counter, Gauge, Histogram

from robonav.policies.base import Policy
from robonav.runtime.mission import State
from robonav.runtime.robot import SensorData
from robonav.safety.supervisor import Decision

LATENCY_BUCKETS = (0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.05, 0.1, 1.0)


class Metrics:
    """Has the same record() method as Recorder, so the control loop can use both."""

    def __init__(self, registry: CollectorRegistry = REGISTRY):
        self.state = Gauge(
            "robonav_state", "1 for the current mission state, 0 for the others",
            ["state"], registry=registry)
        self.nearest = Gauge(
            "robonav_nearest_metres", "Shortest LiDAR distance", registry=registry)
        self.scan_age = Gauge(
            "robonav_scan_age_seconds", "How old the newest scan is", registry=registry)
        self.speed = Gauge(
            "robonav_speed", "Forward speed in m/s: asked, sent or measured",
            ["kind"], registry=registry)
        self.interventions = Counter(
            "robonav_interventions", "Commands changed by the supervisor",
            ["reason"], registry=registry)
        self.missions = Counter(
            "robonav_missions", "Finished missions", ["outcome"], registry=registry)
        self.latency = Histogram(
            "robonav_policy_seconds", "Time the policy needs for one answer",
            buckets=LATENCY_BUCKETS, registry=registry)

    def record(
        self, now: float, data: SensorData, asked: tuple[float, float],
        decision: Decision, state: State,
    ) -> None:
        for s in State:
            self.state.labels(s.value).set(s is state)
        self.nearest.set(np.min(data.scan))
        self.scan_age.set(now - data.scan_time)
        self.speed.labels("asked").set(asked[0])
        self.speed.labels("sent").set(decision.v)
        self.speed.labels("measured").set(data.v)
        if decision.reason:
            self.interventions.labels(decision.reason).inc()
        if state in (State.GOAL_REACHED, State.FAILED):
            self.missions.labels(state.value).inc()


class TimedPolicy(Policy):
    """Wraps another policy and measures how long each answer takes."""

    def __init__(self, policy: Policy, metrics: Metrics):
        self.policy = policy
        self.metrics = metrics
        self.name = policy.name

    def reset(self) -> None:
        self.policy.reset()

    def predict(self, obs: np.ndarray) -> np.ndarray:
        started = time.perf_counter()
        try:
            return self.policy.predict(obs)
        finally:
            self.metrics.latency.observe(time.perf_counter() - started)