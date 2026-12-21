"""Model registry transitions with hard metric gates.

Working already (pure logic, fully tested):
- validate_transition: allowed stage graph.
- check_gates: rejects runs with missing or failed gate metrics.

What to implement (week 3):
- register_run(mlflow_run_id): create model version from the run artifact.
- promote(name, version, stage): guarded transition -> set MLflow alias
  (`@staging`, `@canary`, `@production`) after validate_transition +
  check_gates pass; Canary->Production additionally requires an observed
  canary window (canary.read_observation). Keep all registry mutation inside
  this module; nothing else calls MlflowClient stage APIs.
"""
from __future__ import annotations

from dataclasses import dataclass

# Stage graph. Retired is terminal; a rolled-back version never returns.
ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "None": frozenset({"Staging"}),
    "Staging": frozenset({"Canary", "None"}),
    "Canary": frozenset({"Production", "Staging", "Retired"}),
    "Production": frozenset({"Retired"}),  # only via rollback supersede
    "Retired": frozenset(),
}
STAGES: frozenset[str] = frozenset(ALLOWED_TRANSITIONS)


class TransitionError(ValueError):
    """Raised when a stage transition is not allowed by the graph."""


@dataclass(frozen=True)
class GateThresholds:
    """Promotion gates. Every value is a TARGET from docs/evaluation-plan.md."""

    min_auc_roc: float = 0.78
    min_auc_pr: float = 0.45
    max_ece: float = 0.05
    max_ece_regression: float = 0.02  # vs current Production
    max_psi_feature: float = 0.25
    min_parity_ratio: float = 0.80


def validate_transition(current: str, new: str) -> None:
    """Raise TransitionError unless current -> new is in the stage graph."""
    if current not in STAGES or new not in STAGES:
        raise TransitionError(f"unknown stage in {current!r} -> {new!r}")
    if new not in ALLOWED_TRANSITIONS[current]:
        raise TransitionError(
            f"transition {current} -> {new} not allowed; "
            f"permitted: {sorted(ALLOWED_TRANSITIONS[current]) or 'terminal'}"
        )


def check_gates(
    metrics: dict[str, float],
    thresholds: GateThresholds = GateThresholds(),
    production_ece: float | None = None,
) -> list[str]:
    """Return gate failure reasons; empty list means the run may promote.

    NaN/missing gate metrics count as failures (a run that did not compute
    calibration cannot ship to a credit decision).
    """

    def get(name: str) -> float | None:
        v = metrics.get(name)
        if v is None:
            return None
        if v != v:  # NaN
            return None
        return float(v)

    failures: list[str] = []
    checks = [
        ("auc_roc", get("auc_roc"), lambda v: v >= thresholds.min_auc_roc, f">= {thresholds.min_auc_roc}"),
        ("auc_pr", get("auc_pr"), lambda v: v >= thresholds.min_auc_pr, f">= {thresholds.min_auc_pr}"),
        ("ece", get("ece"), lambda v: v <= thresholds.max_ece, f"<= {thresholds.max_ece}"),
        ("psi_max_feature", get("psi_max_feature"),
         lambda v: v < thresholds.max_psi_feature, f"< {thresholds.max_psi_feature}"),
        ("parity_ratio", get("parity_ratio"),
         lambda v: v >= thresholds.min_parity_ratio, f">= {thresholds.min_parity_ratio}"),
    ]
    for name, value, ok, bound in checks:
        if value is None:
            failures.append(f"{name}: missing or NaN (required, {bound})")
        elif not ok(value):
            failures.append(f"{name}: {value:.4f} violates {bound}")
    if production_ece is not None:
        ece = get("ece")
        if ece is not None and ece > production_ece + thresholds.max_ece_regression:
            failures.append(
                f"ece: {ece:.4f} regresses > {thresholds.max_ece_regression} vs production {production_ece:.4f}"
            )
    return failures
