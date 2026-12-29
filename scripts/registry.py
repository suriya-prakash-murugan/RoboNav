"""Usage:
uv run python scripts/registry.py promote --run ppo_steady --seed 2
uv run python scripts/registry.py show
uv run python scripts/registry.py rollback
"""
import argparse

from robonav.registry.models import GateFailed, ModelRegistry

parser = argparse.ArgumentParser()
parser.add_argument("action", choices=["promote", "show", "rollback"])
parser.add_argument("--run")
parser.add_argument("--seed", type=int)
args = parser.parse_args()

registry = ModelRegistry()
if args.action == "promote":
    if args.run is None or args.seed is None:
        parser.error("promote needs --run and --seed")
    try:
        print(f"Promoted: version {registry.promote(args.run, args.seed)} is the champion")
    except GateFailed as reason:
        raise SystemExit(f"REFUSED: {reason}")
elif args.action == "rollback":
    print(f"Rolled back: version {registry.rollback()} is the champion")

print(f"champion: {registry.version('champion')}   previous: {registry.version('previous')}")