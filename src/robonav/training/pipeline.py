"""Train, score and record one policy."""
import math
from pathlib import Path

import mlflow

from robonav.evaluation.runner import run_episode, summarize
from robonav.evaluation.splits import load_split
from robonav.policies.sb3_policy import SB3Policy
from robonav.training.config import TrainConfig
from robonav.training.tracking import EXPERIMENT, TRACKING_URI, log_run_details
from robonav.training.train_ppo import train


def run_training(
    config: TrainConfig,
    output_dir: Path = Path("models"),
    tracking_uri: str = TRACKING_URI,
    eval_rooms: int = 100,
) -> dict[str, float]:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"{config.run_name}_seed{config.seed}"):
        log_run_details(config)
        path = train(config, output_dir)

        policy = SB3Policy(path)
        rooms = load_split("validation")[:eval_rooms]
        scores = summarize([run_episode(policy, room) for room in rooms])
        mlflow.log_metrics({
            f"val.{name}": value for name, value in scores.items() if math.isnan(value) == value
        })
        mlflow.log_artifact(str(path))
    return scores