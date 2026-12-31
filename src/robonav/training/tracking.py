"""Records every training run in MLflow."""
import subprocess
from dataclasses import asdict
from importlib.metadata import version

import mlflow
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import KVWriter

from robonav.envs.rewards import RewardConfig
from robonav.training.config import TrainConfig

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "robonav"


class MLflowWriter(KVWriter):
    """Receives the same numbers that SB3 sends to TensorBoard."""

    def write(self, key_values, key_excluded, step=0) -> None:
        numbers = {k: float(v) for k, v in key_values.items() if isinstance(v, (int, float))}
        mlflow.log_metrics(numbers, step=step)

    def close(self) -> None:
        pass


class MLflowCallback(BaseCallback):
    def _on_training_start(self) -> None:
        self.logger.output_formats.append(MLflowWriter())

    def _on_step(self) -> bool:
        return True


def git(*args: str) -> str:
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    return result.stdout.strip()


def log_run_details(config: TrainConfig) -> None:
    """Everything needed to repeat this run."""
    mlflow.log_params(config.model_dump())
    mlflow.log_params({f"reward.{k}": v for k, v in asdict(RewardConfig()).items()})
    mlflow.set_tags({
        "git_commit": git("rev-parse", "HEAD") or "unknown",
        "git_dirty": str(bool(git("status", "--porcelain"))),
        **{pkg: version(pkg) for pkg in ("stable-baselines3", "torch", "numpy", "gymnasium")},
    })