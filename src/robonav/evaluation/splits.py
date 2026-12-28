"""Fixed rooms, so every controller takes the same exam."""
import numpy as np

from robonav.sim.scenario import Scenario, random_scenario

# name: (first seed, number of rooms)
# Training must use seeds below 10,000.
SPLITS = {
    "validation": (10_000, 100),
    "test": (20_000, 200),  # final benchmark only (Phase 6)
}


def load_split(name: str) -> list[Scenario]:
    first_seed, count = SPLITS[name]
    return [
        random_scenario(np.random.default_rng(seed))
        for seed in range(first_seed, first_seed + count)
    ]