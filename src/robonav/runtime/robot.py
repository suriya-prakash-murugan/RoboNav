"""What our software needs from any robot, simulated or real."""
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from robonav.geometry import Pose


@dataclass(frozen=True)
class SensorData:
    scan: np.ndarray
    scan_time: float  # when the scan was measured, in seconds
    pose: Pose
    v: float
    omega: float
    odom_time: float  # when pose and speed were measured


class RobotInterface(ABC):
    @abstractmethod
    def now(self) -> float:
        """The robot's clock, in seconds."""

    @abstractmethod
    def read(self) -> SensorData:
        """The latest sensor data, however old it is."""

    @abstractmethod
    def send(self, v: float, omega: float) -> None:
        """Ask the robot to drive at this speed (m/s, rad/s)."""

    @abstractmethod
    def wait(self, seconds: float) -> None:
        """Let time pass until the next control step."""

    def stop(self) -> None:
        self.send(0.0, 0.0)