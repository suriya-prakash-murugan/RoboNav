"""Usage: uv run python scripts/train.py --config configs/train/ppo.yaml --seed 0"""
import argparse

from robonav.training.config import TrainConfig, load_config
from robonav.training.pipeline import run_training

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/train/ppo.yaml")
parser.add_argument("--seed", type=int, help="replace the seed in the config")
args = parser.parse_args()

config = load_config(args.config)
if args.seed is not None:
    config = TrainConfig(**{**config.model_dump(), "seed": args.seed})

scores = run_training(config)
print(f"\n{config.run_name}, seed {config.seed}")
for name in ("success_rate", "collision_rate", "timeout_rate"):
    print(f"{name:16}{scores[name]:.2f}")