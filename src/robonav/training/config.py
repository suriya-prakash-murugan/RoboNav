"""Training settings, checked before training starts."""
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class TrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_name: str
    seed: int = Field(ge=0, lt=9_000)  # seeds from 10,000 up belong to evaluation
    total_steps: int = Field(gt=0)
    n_envs: int = Field(gt=0)
    n_steps: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    n_epochs: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    gamma: float = Field(gt=0, lt=1)
    normalize_reward: bool = False


def load_config(path: str | Path) -> TrainConfig:
    return TrainConfig(**yaml.safe_load(Path(path).read_text()))