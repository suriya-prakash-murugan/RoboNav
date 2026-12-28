"""Usage: uv run python scripts/train.py --config configs/train/ppo.yaml"""
import argparse
import time

from robonav.training.config import load_config
from robonav.training.train_ppo import train

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/train/ppo.yaml")
args = parser.parse_args()

started = time.perf_counter()
path = train(load_config(args.config))
print(f"Saved {path} after {(time.perf_counter() - started) / 60:.1f} minutes")