import numpy as np
import pytest
import mlflow
from pydantic import ValidationError

from robonav.policies.sb3_policy import SB3Policy
from robonav.training.config import TrainConfig, load_config
from robonav.training.train_ppo import train
from robonav.training.pipeline import run_training

TINY = dict(
    run_name="tiny", seed=0, total_steps=64, n_envs=2, n_steps=32,
    batch_size=32, n_epochs=1, learning_rate=0.0003, gamma=0.995,
)


def test_config_file_loads():
    assert load_config("configs/train/ppo.yaml").n_envs == 8


def test_misspelled_setting_is_rejected():
    with pytest.raises(ValidationError):
        TrainConfig(**TINY, learning_rte=0.001)


def test_tiny_run_is_trained_scored_and_recorded(tmp_path):
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    scores = run_training(
        TrainConfig(**TINY), output_dir=tmp_path, tracking_uri=uri, eval_rooms=2
    )
    assert scores["episodes"] == 2

    action = SB3Policy(tmp_path / "tiny_seed0.zip").predict(np.zeros(31, dtype=np.float32))
    assert action.shape == (2,)

    run = mlflow.search_runs(experiment_names=["robonav"]).iloc[0]
    assert run["params.gamma"] == "0.995"
    assert run["tags.git_commit"]
    assert "metrics.val.success_rate" in run