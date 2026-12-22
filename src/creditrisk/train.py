"""Training entry points: LR baseline, LightGBM, PyTorch MLP -> MLflow runs.

Working already:
- Metrics dictionary contract (build_metrics_payload) and gate names shared
  with registry.py, so a run either has every gate metric or fails loudly.

What to implement (week 2):
- train_logistic_baseline: WoE-coded sklearn LogisticRegression; keep it
  honest and simple - this is the reference every other model must beat.
- train_lightgbm: early stopping on the chronological valid split only.
- train_mlp: 2-3 layer PyTorch net, BCEWithLogits, CPU, fixed seed.
- run_experiment: open an MLflow run; log params (dvc_rev, label_version,
  feature_list_hash, seed), metrics (payload below), artifacts (model +
  reference quantiles + calibration curve png). Never register from here;
  registration is registry.py's gated job.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

GATE_METRICS: tuple[str, ...] = (
    "auc_roc",
    "auc_pr",
    "ks",
    "ece",
    "brier",
    "psi_max_feature",
    "parity_ratio",
)


@dataclass
class TrainArtifacts:
    """Everything one training run must produce for the gate to be checkable."""

    model: Any
    metrics: dict[str, float]
    params: dict[str, str | int | float] = field(default_factory=dict)
    feature_names: list[str] = field(default_factory=list)
    score_distribution: Any = None  # numpy arrays for PSI reference

    def validate(self) -> list[str]:
        """Return names of missing gate metrics; empty list means registrable."""
        return [m for m in GATE_METRICS if m not in self.metrics]


def build_metrics_payload(
    y_true: Any,
    y_score: Any,
    feature_psi: dict[str, float] | None = None,
    slice_approval_rates: dict[str, float] | None = None,
) -> dict[str, float]:
    """Compute the full metric set from labels + predicted probabilities.

    Uses sklearn for discrimination/calibration (target conventions:
    ECE over 15 equal-width bins; ks = max|TPR-FPR|). psi_max_feature and
    parity_ratio pass through from drift.py computations; if either is None
    the payload carries NaN and registry.check_gates will reject the model.
    """
    import numpy as np
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_score, dtype=float)
    fpr, tpr, _ = roc_curve(y, s)
    ece = expected_calibration_error(y, s, n_bins=15)
    return {
        "auc_roc": float(roc_auc_score(y, s)),
        "auc_pr": float(average_precision_score(y, s)),
        "ks": float(np.max(tpr - fpr)),
        "ece": float(ece),
        "brier": float(brier_score_loss(y, s)),
        "psi_max_feature": float("nan") if not feature_psi else float(max(feature_psi.values())),
        "parity_ratio": float("nan") if not slice_approval_rates else _min_max_ratio(slice_approval_rates),
    }


def _min_max_ratio(rates: dict[str, float]) -> float:
    """Approval-rate parity: min slice rate over max slice rate (four-fifths).

    A rate of exactly 0 is the most informative value a slice can carry — that
    group was denied every application — so it is the numerator, not something
    to filter out. Only unmeasurable input (an empty slice map, a NaN rate, or
    no approvals anywhere) yields NaN, which `check_gates` counts as a gate
    failure rather than silently dropping the group from the comparison.
    """
    vals = [float(r) for r in rates.values()]
    if not vals or any(v != v for v in vals):
        return float("nan")
    top = max(vals)
    return min(vals) / top if top > 0 else float("nan")


def expected_calibration_error(y_true: Any, y_prob: Any, n_bins: int = 15) -> float:
    """ECE: mean |mean prob - observed rate| over equal-width probability bins.

    Working implementation (small, no sklearn dependency needed).
    """
    import numpy as np

    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total, err = 0.0, 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=False):
        mask = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        n = int(mask.sum())
        if n:
            err += n * abs(p[mask].mean() - y[mask].mean())
            total += n
    return err / total if total else float("nan")
