"""Parity has to be able to see the slice that got nothing.

`docs/evaluation-plan.md` sells approval-rate parity as "a ship gate, not a
report" (ratio >= 0.80, the four-fifths reference) precisely because identical
AUC can hide discriminatory approval. `_min_max_ratio` filtered `if r > 0`
before taking the minimum, so the worst slice a credit model can have — a group
denied every application — was removed from the metric instead of becoming the
numerator. {'M': 0.5, 'F': 0.0} reported a perfect 1.00 and `check_gates`
promoted it.
"""
from __future__ import annotations

import math

import pytest

from creditrisk.registry import GateThresholds, check_gates
from creditrisk.train import _min_max_ratio


def test_a_fully_denied_slice_is_the_worst_ratio_not_an_invisible_one() -> None:
    assert _min_max_ratio({"M": 0.5, "F": 0.0}) == 0.0


def test_the_ship_gate_fails_total_denial_instead_of_passing_it() -> None:
    metrics = {
        "auc_roc": 0.82,
        "auc_pr": 0.55,
        "ece": 0.02,
        "psi_max_feature": 0.01,
        "parity_ratio": _min_max_ratio({"M": 0.5, "F": 0.0}),
    }
    failures = check_gates(metrics, GateThresholds())
    assert any("parity_ratio" in f for f in failures), failures


@pytest.mark.parametrize(
    ("rates", "expected"),
    [
        ({"M": 0.4, "F": 0.4}, 1.0),
        ({"young": 0.1, "old": 0.5}, 0.2),
        ({"a": 0.9, "b": 0.9, "c": 0.72}, 0.8),
    ],
)
def test_healthy_slices_are_unchanged(rates: dict[str, float], expected: float) -> None:
    assert _min_max_ratio(rates) == pytest.approx(expected)


def test_an_unmeasurable_slice_makes_the_metric_unmeasurable_not_dropped() -> None:
    """A slice with no rows cannot evidence fairness; the gate must see NaN."""
    assert math.isnan(_min_max_ratio({"M": 0.9, "F": float("nan")}))


def test_no_approvals_anywhere_is_not_a_perfect_ratio() -> None:
    assert math.isnan(_min_max_ratio({"M": 0.0, "F": 0.0}))


def test_empty_slices_stay_unmeasurable() -> None:
    assert math.isnan(_min_max_ratio({}))
