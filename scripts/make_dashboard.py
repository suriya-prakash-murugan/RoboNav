"""Writes the Grafana dashboard. Edit this file, not the JSON.

uv run python scripts/make_dashboard.py
"""
import json
from pathlib import Path

PATH = Path("monitoring/grafana/dashboards/robonav.json")


def panel(title, kind, x, y, width, queries, unit="none", limit=None, **options):
    """One box on the dashboard. The page is 24 units wide."""
    defaults = {"unit": unit, "min": 0}
    if limit is not None:  # draw a red line at this value
        defaults["thresholds"] = {"mode": "absolute", "steps": [
            {"color": "green", "value": None}, {"color": "red", "value": limit}]}
        defaults["custom"] = {"thresholdsStyle": {"mode": "line"}}
    defaults.update(options)
    return {
        "title": title, "type": kind,
        "datasource": {"type": "prometheus", "uid": "prometheus"},
        "gridPos": {"x": x, "y": y, "w": width, "h": 7},
        "targets": [
            {"refId": chr(65 + i), "expr": query, "legendFormat": legend}
            for i, (query, legend) in enumerate(queries)
        ],
        "fieldConfig": {"defaults": defaults, "overrides": []},
    }


ON_OFF = [{"type": "value", "options": {
    "0": {"text": " ", "color": "transparent"}, "1": {"text": "active", "color": "green"}}}]
SUCCESS = 'sum(robonav_missions_total{outcome="goal reached"}) / sum(robonav_missions_total)'
P99 = "histogram_quantile(0.99, sum by (le) (rate(robonav_policy_seconds_bucket[1m])))"

panels = [
    panel("Success rate", "stat", 0, 0, 4, [(SUCCESS, "")], unit="percentunit"),
    panel("Finished missions", "stat", 4, 0, 5,
          [("robonav_missions_total", "{{outcome}}")]),
    panel("Mission state", "state-timeline", 9, 0, 15,
          [("robonav_state", "{{state}}")], mappings=ON_OFF),
    panel("Speed: asked, sent, measured", "timeseries", 0, 7, 12,
          [("robonav_speed", "{{kind}}")], unit="velocityms"),
    panel("Nearest obstacle", "timeseries", 12, 7, 12,
          [("robonav_nearest_metres", "nearest")], unit="lengthm"),
    panel("Supervisor interventions per second", "timeseries", 0, 14, 8,
          [("sum by (reason) (rate(robonav_interventions_total[10s]))", "{{reason}}")]),
    panel("Scan age (red line: safety stop)", "timeseries", 8, 14, 8,
          [("robonav_scan_age_seconds", "scan age")], unit="s", limit=0.5),
    panel("Policy latency, p99 (deadline: 50 ms)", "timeseries", 16, 14, 8,
          [(P99, "p99")], unit="s"),
]

PATH.parent.mkdir(parents=True, exist_ok=True)
PATH.write_text(json.dumps({
    "uid": "robonav", "title": "RoboNav mission control", "refresh": "1s",
    "time": {"from": "now-5m", "to": "now"}, "panels": panels,
}, indent=2))
print(f"Wrote {PATH}")