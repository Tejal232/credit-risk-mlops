"""A run that never measured calibration cannot be promoted, and an ECE
regression against current production blocks Canary -> Production."""
import math

from creditrisk.registry import GateThresholds, check_gates

PASSING = {
    "auc_roc": 0.80,
    "auc_pr": 0.50,
    "ece": 0.04,
    "psi_max_feature": 0.08,
    "parity_ratio": 0.88,
}


def test_missing_gate_metrics_are_failures_not_null_passes() -> None:
    failures = check_gates({})
    assert len(failures) >= 5  # every required metric reported missing/NaN


def test_nan_metric_fails_even_when_others_pass() -> None:
    m = dict(PASSING, psi_max_feature=math.nan)
    failures = check_gates(m)
    assert any("psi_max_feature" in f for f in failures)


def test_ece_regression_against_production_blocks_promotion() -> None:
    m = dict(PASSING, ece=0.049)
    failures = check_gates(m, production_ece=0.02)  # 0.049 > 0.02 + 0.02 target
    assert any("ece" in f and "regress" in f for f in failures)


def test_clean_run_passes_all_gates() -> None:
    assert check_gates(PASSING, GateThresholds()) == []
