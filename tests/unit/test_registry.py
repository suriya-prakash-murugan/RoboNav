import mlflow
import pytest

from robonav.registry.gate import check
from robonav.registry.models import GateFailed, ModelRegistry
from robonav.training.tracking import EXPERIMENT

GOOD = {"episodes": 100, "success_rate": 0.97, "collision_rate": 0.01, "latency_p99_ms": 0.3}


def test_good_model_passes():
    assert check(GOOD, git_dirty=False) == []


@pytest.mark.parametrize("change", [
    {"success_rate": 0.90}, {"collision_rate": 0.05}, {"latency_p99_ms": 50}, {"episodes": 5},
])
def test_each_rule_can_refuse_a_model(change):
    assert len(check({**GOOD, **change}, git_dirty=False)) == 1


def test_uncommitted_code_is_refused():
    assert check(GOOD, git_dirty=True)


def record_run(seed, tmp_path, **changes):
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run():
        mlflow.log_params({"run_name": "demo", "seed": seed})
        mlflow.log_metrics({f"val.{k}": v for k, v in {**GOOD, **changes}.items()})
        mlflow.set_tag("git_dirty", "False")
        file = tmp_path / f"demo_seed{seed}.zip"
        file.write_text(f"model {seed}")
        mlflow.log_artifact(str(file))


def test_promote_refuse_and_rollback(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    registry = ModelRegistry(f"sqlite:///{tmp_path}/mlflow.db")
    record_run(0, tmp_path)
    record_run(1, tmp_path)
    record_run(2, tmp_path, collision_rate=0.2)

    registry.promote("demo", 0)
    registry.promote("demo", 1)
    assert registry.champion_path().read_text() == "model 1"

    with pytest.raises(GateFailed):
        registry.promote("demo", 2)
    assert registry.champion_path().read_text() == "model 1"

    registry.rollback()
    assert registry.champion_path().read_text() == "model 0"