"""Extra numbers to record while PPO trains."""
from collections import deque

from stable_baselines3.common.callbacks import BaseCallback


class CollisionRateCallback(BaseCallback):
    """Logs the share of the last 100 episodes that ended in a crash."""

    def __init__(self):
        super().__init__()
        self.recent = deque(maxlen=100)

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.recent.append(info["collided"])
        return True

    def _on_rollout_end(self) -> None:
        if self.recent:
            self.logger.record("rollout/collision_rate", sum(self.recent) / len(self.recent))