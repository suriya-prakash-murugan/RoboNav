"""Train one PPO policy from a config."""
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback

from robonav.training.callbacks import CollisionRateCallback
from robonav.training.tracking import MLflowCallback
from robonav.envs.navigation_env import NavigationEnv
from robonav.training.config import TrainConfig


def train(config: TrainConfig, output_dir: Path = Path("models")) -> Path:
    torch.set_num_threads(1)  # small network: extra threads only add overhead
    envs = make_vec_env(NavigationEnv, n_envs=config.n_envs, seed=config.seed)
    if config.normalize_reward:
        envs = VecNormalize(envs, norm_obs=False, norm_reward=True, gamma=config.gamma)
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
    checkpoints = CheckpointCallback(
        save_freq=max(250_000 // config.n_envs, 1),  # counted per env
        save_path=str(output_dir / "checkpoints" / name),
    )
    model.learn(total_timesteps=config.total_steps, callback=[CollisionRateCallback(), MLflowCallback(), checkpoints], tb_log_name=name, log_interval=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{name}.zip"
    model.save(path)
    envs.close()
    return path