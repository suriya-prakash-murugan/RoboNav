"""Copy the champion to models/champion.zip, so the Docker robot needs no MLflow."""
from pathlib import Path

from stable_baselines3 import PPO

from robonav.registry.models import ModelRegistry

TARGET = Path("models/champion.zip")


def main() -> None:
    TARGET.parent.mkdir(exist_ok=True)
    PPO.load(ModelRegistry().champion_path(), device="cpu").save(TARGET)
    print(f"Saved {TARGET} ({TARGET.stat().st_size / 1000:.0f} kB)")


if __name__ == "__main__":
    main()