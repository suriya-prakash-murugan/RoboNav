"""Writes down every control step, like the black box of an aeroplane."""
import json
from pathlib import Path

import numpy as np

from robonav.runtime.mission import State
from robonav.runtime.robot import SensorData
from robonav.safety.supervisor import Decision


class Recorder:
    def __init__(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("w", buffering=1)  # save after every line

    def record(
        self, now: float, data: SensorData, asked: tuple[float, float],
        decision: Decision, state: State,
    ) -> None:
        numbers = {
            "time": now, "x": data.pose.x, "y": data.pose.y, "theta": data.pose.theta,
            "v": data.v, "omega": data.omega, "nearest": np.min(data.scan),
            "asked_v": asked[0], "asked_omega": asked[1],
            "sent_v": decision.v, "sent_omega": decision.omega,
        }
        line = {name: round(float(value), 4) for name, value in numbers.items()}
        line["reason"] = decision.reason
        line["state"] = state.value
        self.file.write(json.dumps(line) + "\n")

    def close(self) -> None:
        self.file.close()


def load_drive(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines()]