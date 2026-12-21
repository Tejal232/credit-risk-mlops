"""Headline proof 1 (automated): the simulated drift event must alert and arm rollback."""
import json
from pathlib import Path

import numpy as np

from creditrisk.drift import check_window, simulate_drift_event


def test_simulation_produces_critical_feature_and_arms_trigger(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = simulate_drift_event()
    critical = {k: v for k, v in result.items() if k != "control_dtiratio" and v >= 0.25}
    assert critical, "drift simulation must breach the critical PSI band"
    assert result["control_dtiratio"] < 0.10, "control window must not false-alarm"
    trigger = Path("artifacts/state/rollback_trigger.json")
    assert trigger.exists()
    assert json.loads(trigger.read_text())["reason"].startswith("critical PSI")
    assert Path("logs/alerts.jsonl").exists()


def test_check_window_emits_jsonl_alerts_per_level(tmp_path) -> None:
    rng = np.random.default_rng(2)
    reference = {"f": rng.normal(0, 1, 5000)}
    window = {"f": rng.normal(1.0, 1.5, 2000)}
    alerts_path = tmp_path / "alerts.jsonl"
    values = check_window(reference, window, alerts_path, tmp_path / "state")
    assert values["f"] >= 0.25
    rec = json.loads(alerts_path.read_text().splitlines()[-1])
    assert rec["level"] == "critical" and rec["feature"] == "f"
