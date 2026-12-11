"""PSI must separate in-distribution windows from shifted ones at the 0.1/0.25 bands."""
import numpy as np

from creditrisk.drift import CRITICAL_PSI, WARN_PSI, classify, psi


def test_same_distribution_scores_near_zero_and_not_classified() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 10_000)
    cur = rng.normal(0, 1, 3_000)
    value = psi(ref, cur)
    assert value < WARN_PSI
    assert classify(value) is None


def test_mean_and_spread_shift_crosses_critical_band() -> None:
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, 10_000)
    cur = rng.normal(1.5, 2.0, 3_000)
    value = psi(ref, cur)
    assert value >= CRITICAL_PSI
    assert classify(value) == "critical"


def test_constant_reference_column_does_not_explode_psi() -> None:
    ref = np.zeros(500)
    cur = np.concatenate([np.zeros(400), np.ones(100)])
    assert np.isfinite(psi(ref, cur))
    assert classify(psi(ref, cur)) == "critical"  # 20% moved: real drift
