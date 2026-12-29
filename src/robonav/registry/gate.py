"""Rules a model must pass before it may drive the robot."""

MIN_SUCCESS = 0.95
MAX_COLLISION = 0.03
MAX_LATENCY_P99_MS = 10.0
MIN_EPISODES = 100


def check(scores: dict[str, float], git_dirty: bool) -> list[str]:
    """Return the reasons for refusing this model; an empty list means it passed."""
    problems = []
    if scores["episodes"] < MIN_EPISODES:
        problems.append(f"tested in only {scores['episodes']:.0f} rooms")
    if scores["success_rate"] < MIN_SUCCESS:
        problems.append(f"success {scores['success_rate']:.2f} is below {MIN_SUCCESS}")
    if scores["collision_rate"] > MAX_COLLISION:
        problems.append(f"collisions {scores['collision_rate']:.2f} are above {MAX_COLLISION}")
    if scores["latency_p99_ms"] > MAX_LATENCY_P99_MS:
        problems.append(f"latency {scores['latency_p99_ms']:.1f} ms is above {MAX_LATENCY_P99_MS}")
    if git_dirty:
        problems.append("trained from uncommitted code")
    return problems