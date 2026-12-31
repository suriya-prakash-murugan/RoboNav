import re
from pathlib import Path

from prometheus_client import CollectorRegistry

from robonav.telemetry.metrics import Metrics

DASHBOARD = Path(__file__).parents[2] / "monitoring/grafana/dashboards/robonav.json"


def test_the_dashboard_only_uses_metrics_that_exist():
    registry = CollectorRegistry()
    Metrics(registry)
    published = {metric.name for metric in registry.collect()}
    used = set(re.findall(r"robonav_\w+", DASHBOARD.read_text()))
    used = {re.sub("_(total|bucket)$", "", name) for name in used}
    assert used == published