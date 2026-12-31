"""Draws the benchmark results for the README and the report.

uv run python scripts/plot_benchmark.py --split test
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from final_benchmark import SYSTEMS, wilson

from robonav.evaluation.conditions import CONDITIONS

COLORS = dict(zip(SYSTEMS, ("#257de0", "#f47230", "#00b894"), strict=True))
WIDTH = 0.25  # of one bar

parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=["validation", "test"], default="validation")
args = parser.parse_args()

with open(f"runs/benchmark/{args.split}.csv") as file:
    rows = list(csv.DictReader(file))


def outcomes(system: str, condition: str) -> list[str]:
    return [r["outcome"] for r in rows
            if r["system"] == system and r["condition"] == condition]


figure, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, layout="constrained")
for i, (system, color) in enumerate(COLORS.items()):
    for j, condition in enumerate(CONDITIONS):
        results = outcomes(system, condition)
        n, x = len(results), j + (i - 1) * WIDTH
        rate = results.count("success") / n
        low, high = wilson(results.count("success"), n)
        top.errorbar(x, 100 * rate, yerr=[[100 * (rate - low)], [100 * max(high - rate, 0)]],
                     fmt="o", color=color, ms=8, capsize=4, label=system if j == 0 else None)
        top.annotate(f"{100 * rate:.3g}", (x, 100 * rate), xytext=(9, 0),
                     textcoords="offset points", va="center", fontsize=9)
        crashes = 100 * results.count("crash") / n
        bottom.bar(x, crashes, WIDTH * 0.9, color=color)
        bottom.annotate(f"{crashes:.3g}", (x, crashes), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=9)

rooms = len(outcomes("champion", "normal"))
top.set_title(f"Success rate in % ({rooms} {args.split} rooms, lines show the 95% range)", loc="left")
top.set_ylim(40, 103)
top.legend(loc="lower left", frameon=False)
bottom.set_title("Crashes per 100 drives", loc="left")
bottom.set_xticks(range(len(CONDITIONS)), CONDITIONS)
bottom.margins(y=0.15)
for ax in (top, bottom):
    ax.grid(axis="y", color="#e8e8e8")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

path = Path(f"docs/images/benchmark_{args.split}.png")
path.parent.mkdir(parents=True, exist_ok=True)
figure.savefig(path, dpi=130)
print(f"Saved {path}")