"""Asks the policy for an action, but never waits longer than the deadline."""
import time
from concurrent.futures import ThreadPoolExecutor, wait
from concurrent.futures import TimeoutError as TooLate

import numpy as np

from robonav.envs.navigation_env import STOP_ACTION
from robonav.perception.observation import OBS_SIZE
from robonav.policies.base import Policy

DEADLINE = 0.05  # seconds
MAX_MISSES = 3   # this many late answers in a row: stop the robot


class PolicyRunner:
    def __init__(self, policy: Policy, deadline: float = DEADLINE):
        self.policy = policy
        self.deadline = deadline
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.reset()

    def reset(self) -> None:
        self.late_answer = None
        self.last_action = STOP_ACTION
        self.misses = 0

    def warm_up(self) -> None:
        """The first answer of a neural network is slow, so get it out of the way."""
        self.policy.predict(np.zeros(OBS_SIZE, dtype=np.float32))
        self.policy.reset()

    @property
    def too_slow(self) -> bool:
        return self.misses >= MAX_MISSES

    def predict(self, obs: np.ndarray) -> np.ndarray:
        """The policy's action, or the last one if the policy is late."""
        give_up_at = time.monotonic() + self.deadline
        if self.late_answer is not None:
            wait([self.late_answer], timeout=self.deadline)
            if not self.late_answer.done():
                return self._miss()   # still busy with an old question
            self.late_answer = None   # finished, but about old data: throw it away

        answer = self.worker.submit(self.policy.predict, obs)
        try:
            self.last_action = answer.result(timeout=max(give_up_at - time.monotonic(), 0))
        except TooLate:
            self.late_answer = answer
            return self._miss()
        self.misses = 0
        return self.last_action

    def _miss(self) -> np.ndarray:
        self.misses += 1
        if self.too_slow:
            self.last_action = STOP_ACTION
        return self.last_action