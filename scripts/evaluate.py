"""Score the controllers on the same rooms and save the results."""
import argparse
import json
from pathlib import Path

from robonav.evaluation.runner import run_episode, summarize
from robonav.evaluation.splits import SPLITS, load_split
from robonav.policies.random_policy import RandomPolicy
from robonav.policies.reactive import ReactivePolicy
from robonav.policies.sb3_policy import SB3Policy

parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=SPLITS, default="validation")
parser.add_argument("--model", help="path to a trained PPO model")
args = parser.parse_args()

policies = [RandomPolicy(), ReactivePolicy()]
if args.model:
    policies.append(SB3Policy(args.model))

scenarios = load_split(args.split)
report = {}
for policy in policies:
    results = [run_episode(policy, s) for s in scenarios]
    report[policy.name] = summarize(results)
    failed = [i for i, r in enumerate(results) if r.outcome != "success"]
    if len(failed) <= 20:
        print(f"{policy.name} failed in rooms: {failed}")

names = list(report)
print(f"\n{args.split} split, {len(scenarios)} rooms")
print(f"{'':18}" + "".join(f"{n:>12}" for n in names))
for metric in report[names[0]]:
    print(f"{metric:18}" + "".join(f"{report[n][metric]:12.3f}" for n in names))

path = Path("results") / f"{Path(args.model).stem if args.model else 'baselines'}_{args.split}.json"
path.parent.mkdir(exist_ok=True)
path.write_text(json.dumps(report, indent=2))
print(f"\nSaved to {path}")