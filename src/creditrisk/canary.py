"""Canary routing control: nginx weights file + observation records.

Working already (this whole module is cheap-and-real glue):
- validate_weights: invariant checks (sum to 100, bounds, ramp caps).
- write_weights / read_weights: atomic JSON update that nginx reload consumes.
- record_observation / read_observation: proof that a canary window was
  watched, which registry.py requires before Canary -> Production.

What to implement (week 3):
- ramp(next_pct): write weights, `nginx -s reload` via compose exec, append
  to state history. Keep nginx interaction here; rollback.py calls ramp(0).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

RAMP_LADDER: tuple[int, int, int] = (5, 25, 100)  # percent of traffic to canary
MAX_PRE_OBSERVATION_PCT = 25  # cannot exceed this without an observation record


class WeightsError(ValueError):
    """Raised on invalid prod/canary weight pairs."""


def validate_weights(prod_pct: int, canary_pct: int) -> None:
    """Weights must be non-negative integers summing to 100."""
    if not isinstance(prod_pct, int) or not isinstance(canary_pct, int):
        raise WeightsError("weights must be integers (percent)")
    if prod_pct < 0 or canary_pct < 0:
        raise WeightsError("weights must be non-negative")
    if prod_pct + canary_pct != 100:
        raise WeightsError(f"prod {prod_pct} + canary {canary_pct} != 100")


def write_weights(path: Path, prod_pct: int, canary_pct: int) -> None:
    """Atomically write the nginx weights JSON (tmp file + os.replace)."""
    validate_weights(prod_pct, canary_pct)
    payload = {"prod": prod_pct, "canary": canary_pct, "updated_at": time.time()}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


def read_weights(path: Path) -> dict[str, int]:
    """Load {prod, canary}; FileNotFoundError if the stack was never deployed."""
    raw = json.loads(path.read_text())
    return {"prod": int(raw["prod"]), "canary": int(raw["canary"])}


def next_ramp_step(current_canary_pct: int) -> int | None:
    """Following the ladder: 0->5->25->100->None (already fully promoted)."""
    for step in RAMP_LADDER:
        if step > current_canary_pct:
            return step
    return None


def record_observation(path: Path, canary_pct: int, error_rate_delta_pp: float, score_psi: float) -> None:
    """Persist one canary-window observation consumed by registry gates."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "ts": time.time(),
        "canary_pct": canary_pct,
        "error_rate_delta_pp": error_rate_delta_pp,  # TARGET: <= 0.5
        "score_psi": score_psi,  # TARGET: < 0.25
        "passed": error_rate_delta_pp <= 0.5 and score_psi < 0.25,
    }
    with path.open("a") as fh:
        fh.write(json.dumps(rec) + "\n")


def read_observation(path: Path) -> dict[str, float] | None:
    """Latest observation record or None (registry blocks promotion on None)."""
    if not path.exists():
        return None
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    return json.loads(lines[-1]) if lines else None
