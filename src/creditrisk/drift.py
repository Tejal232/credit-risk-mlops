"""Drift monitoring: PSI, ECE-on-matured-labels, parity slices, alerting.

Working already (headline-proof glue):
- psi / score_psi: correct population stability index with quantile bins and
  zero-count smoothing.
- build_reference: per-feature empirical quantiles frozen at training time.
- emit_alert + arm_rollback_trigger: JSONL alert log consumed by rollback.
- simulate_drift_event: runnable demo (python -m creditrisk.drift --replay)
  that injects a shifted scoring window, computes PSI, and arms rollback.

What to implement (week 4):
- nightly job reading scored-request logs + reference artifact from MLflow.
- ECE drift on matured labels (requires the labels table to catch up).
"""
from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

WARN_PSI = 0.10  # investigate (TARGET convention, configurable)
CRITICAL_PSI = 0.25  # arms rollback trigger (TARGET convention)
_EPS = 1e-6


def psi(reference: Sequence[float], current: Sequence[float], bins: int = 10) -> float:
    """Population Stability Index between two 1-D samples.

    Bins are reference quantiles (equal frequency). Zero-share buckets are
    smoothed to _EPS so PSI stays finite. ~0 means same population; 0.25 is
    the standard critical convention encoded in CRITICAL_PSI.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if ref.size == 0 or cur.size == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if edges.size < bins + 1:  # tied quantiles: near-constant reference column
        lo = min(ref.min(), cur.min())
        hi = max(ref.max(), cur.max())
        edges = np.unique(np.linspace(lo, hi, bins + 1)) if hi > lo else np.array([lo])
    if edges.size < 2:  # fully degenerate: invent a finite span around the value
        edges = np.array([edges[0] - 1.0, edges[0] + 1.0])
    edges = edges.astype(float)
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_share = np.clip(ref_counts / ref_counts.sum(), _EPS, None)
    cur_share = np.clip(cur_counts / cur_counts.sum(), _EPS, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def score_psi(reference_scores: Sequence[float], window_scores: Sequence[float]) -> float:
    """PSI on the model's own output distribution (the deploy-level signal)."""
    return psi(reference_scores, window_scores, bins=10)


def build_reference(df, feature_cols: Sequence[str], n_quantiles: int = 100) -> dict[str, np.ndarray]:
    """Freeze per-feature quantile sketches as the drift reference; an artifact."""
    return {
        c: np.quantile(df[c].to_numpy(dtype=float), np.linspace(0, 1, n_quantiles))
        for c in feature_cols
    }


@dataclass(frozen=True)
class DriftAlert:
    """One alert record; `alerts.jsonl` is the audit trail for the drill."""

    ts: float
    level: str  # "warn" | "critical"
    feature: str  # "SCORE" for score-level PSI
    value: float
    threshold: float
    message: str


def classify(psi_value: float) -> str | None:
    if psi_value >= CRITICAL_PSI:
        return "critical"
    if psi_value >= WARN_PSI:
        return "warn"
    return None


def emit_alert(path: Path, alert: DriftAlert) -> None:
    """Append one JSONL alert (idempotency is NOT required: alerts are a log)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(asdict(alert)) + "\n")


def arm_rollback_trigger(state_dir: Path, reason: str) -> Path:
    """Write the trigger file rollback.py (and CI dashboards) consume."""
    state_dir.mkdir(parents=True, exist_ok=True)
    trigger = state_dir / "rollback_trigger.json"
    trigger.write_text(json.dumps({"ts": time.time(), "reason": reason}))
    return trigger


def check_window(
    reference: dict[str, np.ndarray],
    window: dict[str, Sequence[float]],
    alerts_path: Path,
    state_dir: Path,
) -> dict[str, float]:
    """Compute PSI for every feature present in both, emit alerts, return values.

    Any critical PSI arms the rollback trigger once, naming the worst feature.
    """
    values: dict[str, float] = {}
    worst = ("", -1.0)
    for feat, ref in reference.items():
        if feat not in window:
            continue
        v = psi(ref, window[feat])
        values[feat] = v
        level = classify(v)
        if level:
            emit_alert(
                alerts_path,
                DriftAlert(
                    ts=time.time(),
                    level=level,
                    feature=feat,
                    value=v,
                    threshold=CRITICAL_PSI if level == "critical" else WARN_PSI,
                    message=f"PSI {v:.3f} on {feat}",
                ),
            )
        if level == "critical" and v > worst[1]:
            worst = (feat, v)
    if worst[0]:
        arm_rollback_trigger(state_dir, f"critical PSI {worst[1]:.3f} on {worst[0]}")
    return values


def simulate_drift_event(seed: int = 7) -> dict[str, float]:
    """Headline proof, part 1: synthetic in-distribution vs shifted windows.

    Reference = training-time dtiratio (lognormal) and score mix; shifted
    window = 2020-Q1-style stress (higher DTI, higher utilization). Returns
    PSI values and writes alerts + rollback trigger under ./logs + ./artifacts.
    Replace synthetic draws with a real replay of 2020 Q1 rows in week 4.
    """
    rng = np.random.default_rng(seed)
    alerts_path, state_dir = Path("logs/alerts.jsonl"), Path("artifacts/state")
    reference = {
        "dtiratio": rng.lognormal(mean=3.4, sigma=0.35, size=5000),
        "revolving_line_util": rng.beta(2, 5, size=5000),
        "SCORE": rng.beta(1.5, 12, size=5000) * 0.6,
    }
    shifted = {
        "dtiratio": rng.lognormal(mean=3.9, sigma=0.4, size=1500),
        "revolving_line_util": rng.beta(4, 3, size=1500),
        "SCORE": rng.beta(3, 6, size=1500) * 0.8,
    }
    control = {"dtiratio": rng.lognormal(mean=3.4, sigma=0.35, size=1500)}
    out = check_window(reference, shifted, alerts_path, state_dir)
    out["control_dtiratio"] = psi(reference["dtiratio"], control["dtiratio"])
    return out


def main() -> int:
    """CLI: `python -m creditrisk.drift --replay demo` runs the simulation."""
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replay", choices=["demo"], required=True)
    ap.parse_args()
    result = simulate_drift_event()
    print(json.dumps({k: round(v, 4) for k, v in result.items()}, indent=2))
    armed = Path("artifacts/state/rollback_trigger.json")
    print(f"rollback trigger armed: {armed.exists()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
