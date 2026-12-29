"""Show every finished training run, then the average per configuration."""
import mlflow

from robonav.training.tracking import EXPERIMENT, TRACKING_URI

mlflow.set_tracking_uri(TRACKING_URI)
runs = mlflow.search_runs(
    experiment_names=[EXPERIMENT], filter_string="attributes.status = 'FINISHED'"
)
runs = runs.rename(columns={
    "params.run_name": "run",
    "params.seed": "seed",
    "metrics.val.success_rate": "success",
    "metrics.val.collision_rate": "collision",
    "metrics.val.timeout_rate": "timeout",
    "metrics.val.action_change": "jerkiness",
})
scores = ["success", "collision", "timeout", "jerkiness"]
runs = runs.dropna(subset=scores).drop_duplicates(["run", "seed"])  # newest of each

print(runs[["run", "seed", *scores]].sort_values(["run", "seed"]).round(3).to_string(index=False))
print("\nAverage per configuration")
print(runs.groupby("run")[scores].mean().round(3).to_string())