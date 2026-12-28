import numpy as np
import pytest
from pydantic import ValidationError

from robonav.policies.sb3_policy import SB3Policy
from robonav.training.config import TrainConfig, load_config
from robonav.training.train_ppo import train

TINY = dict(
    run_name="tiny", seed=0, total_steps=64, n_envs=2, n_steps=32,
    batch_size=32, n_epochs=1, learning_rate=0.0003, gamma=0.995,
)


def test_config_file_loads():
    assert load_config("configs/train/ppo.yaml").n_envs == 8


def test_misspelled_setting_is_rejected():
    with pytest.raises(ValidationError):
        TrainConfig(**TINY, learning_rte=0.001)


def test_tiny_training_run_saves_a_usable_model(tmp_path):
    path = train(TrainConfig(**TINY), output_dir=tmp_path)
    action = SB3Policy(path).predict(np.zeros(31, dtype=np.float32))
    assert action.shape == (2,)
    assert np.all(np.abs(action) <= 1)