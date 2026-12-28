"""The interface every controller follows."""
from abc import ABC, abstractmethod

import numpy as np


class Policy(ABC):
    name: str

    @abstractmethod
    def predict(self, obs: np.ndarray) -> np.ndarray:
        """31 observation numbers in, 2 action numbers out."""

    def reset(self) -> None:
        """Called at the start of each episode. Most policies need nothing here."""