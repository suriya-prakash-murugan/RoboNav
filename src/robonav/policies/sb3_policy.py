"""Lets a trained PPO model be used like any other Policy."""
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from robonav.policies.base import Policy


class SB3Policy(Policy):
    name = "ppo"

    def __init__(self, path: str | Path):
        self.model = PPO.load(path, device="cpu")

    def predict(self, obs: np.ndarray) -> np.ndarray:
        action, _ = self.model.predict(obs, deterministic=True)
        return action