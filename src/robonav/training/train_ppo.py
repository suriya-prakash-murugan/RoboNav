"""Train one PPO policy from a config."""
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from robonav.envs.navigation_env import NavigationEnv
from robonav.training.config import TrainConfig


def train(config: TrainConfig, output_dir: Path = Path("models")) -> Path:
    torch.set_num_threads(1)  # small network: extra threads only add overhead
    envs = make_vec_env(NavigationEnv, n_envs=config.n_envs, seed=config.seed)
    model = PPO(
        "MlpPolicy",
        envs,
        seed=config.seed,
        n_steps=config.n_steps,
        batch_size=config.batch_size,
        n_epochs=config.n_epochs,
        learning_rate=config.learning_rate,
        gamma=config.gamma,
        device="cpu",
        tensorboard_log="runs/tensorboard",
        verbose=1,
    )
    name = f"{config.run_name}_seed{config.seed}"
    model.learn(total_timesteps=config.total_steps, tb_log_name=name, log_interval=10)

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{name}.zip"
    model.save(path)
    envs.close()
    return path