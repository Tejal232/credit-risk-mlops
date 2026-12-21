"""Gate payload completeness is enforced in code: a run without all gate metrics
is not registrable, and ECE must actually measure miscalibration."""
import numpy as np

from creditrisk.train import GATE_METRICS, TrainArtifacts, build_metrics_payload, expected_calibration_error


def test_missing_gate_metrics_block_registration() -> None:
    art = TrainArtifacts(model=None, metrics={"auc_roc": 0.8}, feature_names=[])
    assert set(art.validate()) == set(GATE_METRICS) - {"auc_roc"}
    full = dict.fromkeys(GATE_METRICS, 0.01)
    assert TrainArtifacts(model=None, metrics=full).validate() == []


def test_payload_requires_psi_and_parity_else_nan_fails_gates() -> None:
    rng = np.random.default_rng(3)
    y = (rng.random(500) < 0.1).astype(int)
    s = np.clip(y * 0.3 + rng.random(500) * 0.4, 0, 1)
    payload = build_metrics_payload(y, s)  # no feature_psi / slice rates passed
    assert np.isnan(payload["psi_max_feature"]) and np.isnan(payload["parity_ratio"])


def test_confidently_wrong_model_has_high_ece_base_rate_model_is_calibrated() -> None:
    y = np.array([0] * 90 + [1] * 10)
    wrong = np.full(100, 0.9)      # predicts default for everyone: miscalibrated
    base_rate = np.full(100, 0.1)  # uniform prediction equal to the observed rate
    assert expected_calibration_error(y, wrong) > 0.5
    assert expected_calibration_error(y, base_rate) < 0.05
