"""Draws a drive that drive.py has recorded.

uv run python scripts/drive.py --room 83     first record it
uv run python scripts/replay.py --room 83    then draw it
"""
import argparse
from pathlib import Path

from robonav.evaluation.splits import load_split
from robonav.runtime.recorder import load_drive
from robonav.telemetry.viewer import DriveViewer

parser = argparse.ArgumentParser()
parser.add_argument("--room", type=int, required=True)
args = parser.parse_args()

recording = Path(f"runs/drives/room_{args.room}.jsonl")
if not recording.exists():
    raise SystemExit(f"No recording yet. Run: uv run python scripts/drive.py --room {args.room}")

viewer = DriveViewer(load_split("validation")[args.room], load_drive(recording))
for ending in (".png", ".gif"):
    path = recording.with_suffix(ending)
    viewer.save(path)
    print(f"Saved {path}")