"""Model versions, and which one is allowed to drive."""
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from robonav.registry.gate import check
from robonav.training.tracking import EXPERIMENT, TRACKING_URI

MODEL_NAME = "robonav-policy"


class GateFailed(Exception):
    pass


class ModelRegistry:
    def __init__(self, tracking_uri: str = TRACKING_URI):
        mlflow.set_tracking_uri(tracking_uri)
        self.client = MlflowClient(tracking_uri)

    def promote(self, run_name: str, seed: int) -> str:
        """Check a training run and, if it passes, make it the champion."""
        run = self._find_run(run_name, seed)
        scores = {
            k.removeprefix("val."): v
            for k, v in run.data.metrics.items() if k.startswith("val.")
        }
        problems = check(scores, git_dirty=run.data.tags.get("git_dirty") != "False")
        if problems:
            raise GateFailed("; ".join(problems))

        try:
            self.client.create_registered_model(MODEL_NAME)
        except MlflowException:
            pass  # it already exists
        new = self.client.create_model_version(
            MODEL_NAME, source=f"{run.info.artifact_uri}/{run_name}_seed{seed}.zip",
            run_id=run.info.run_id,
        )
        old = self.version("champion")
        if old:
            self.client.set_registered_model_alias(MODEL_NAME, "previous", old)
        self.client.set_registered_model_alias(MODEL_NAME, "champion", new.version)
        return new.version

    def rollback(self) -> str:
        """Swap the champion with the previous version."""
        champion, previous = self.version("champion"), self.version("previous")
        if not previous:
            raise RuntimeError("there is no previous version to go back to")
        self.client.set_registered_model_alias(MODEL_NAME, "champion", previous)
        self.client.set_registered_model_alias(MODEL_NAME, "previous", champion)
        return previous

    def version(self, alias: str) -> str | None:
        try:
            return self.client.get_model_version_by_alias(MODEL_NAME, alias).version
        except MlflowException:
            return None

    def champion_path(self) -> Path:
        """The model file the robot should load."""
        champion = self.client.get_model_version_by_alias(MODEL_NAME, "champion")
        return Path(mlflow.artifacts.download_artifacts(
            run_id=champion.run_id, artifact_path=Path(champion.source).name
        ))

    def _find_run(self, run_name: str, seed: int):
        experiment = self.client.get_experiment_by_name(EXPERIMENT)
        runs = self.client.search_runs(
            [experiment.experiment_id],
            f"params.run_name = '{run_name}' and params.seed = '{seed}' "
            "and attributes.status = 'FINISHED'",
            order_by=["attributes.start_time DESC"], max_results=1,
        )
        if not runs:
            raise LookupError(f"no finished run called {run_name} with seed {seed}")
        return runs[0]