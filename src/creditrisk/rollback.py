"""One-command rollback with persisted, audited state.

Working already (headline proof, part 2):
- load_state / save_state: atomic JSON state file.
- execute_rollback: flips nginx weights to 100/0, updates stage bookkeeping,
  appends an audit record, clears the drift trigger, and returns the measured
  duration. Runs fully offline against local files (drill-friendly).

What to implement (week 4):
- registry revert side effects: call MlflowClient to set the failed version
  alias to Retired and re-alias the previous version @production.
- nginx reload via `docker compose exec nginx nginx -s reload`.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class StageRecord:
    ts: float
    action: str  # "promote" | "canary" | "rollback" | "retire"
    model_version: str
    detail: str = ""


@dataclass
class DeployState:
    """Current + previous production pointers and the full audit history."""

    production_version: str | None = None
    previous_production_version: str | None = None
    canary_version: str | None = None
    history: list[StageRecord] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["history"] = [asdict(r) for r in self.history]
        return d

    @classmethod
    def from_dict(cls, raw: dict) -> "DeployState":
        hist = [StageRecord(**r) for r in raw.get("history", [])]
        return cls(
            production_version=raw.get("production_version"),
            previous_production_version=raw.get("previous_production_version"),
            canary_version=raw.get("canary_version"),
            history=hist,
        )


def load_state(path: Path) -> DeployState:
    """Read state.json; missing file means pristine stack (no versions yet)."""
    if not path.exists():
        return DeployState()
    return DeployState.from_dict(json.loads(path.read_text()))


def save_state(path: Path, state: DeployState) -> None:
    """Atomic write (tmp + os.replace) so a crash mid-rollback cannot corrupt state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state.to_dict(), indent=2))
    os.replace(tmp, path)


class RollbackError(RuntimeError):
    """No previous production version exists to roll back to."""


def execute_rollback(
    state_path: Path,
    weights_path: Path,
    trigger_path: Path | None = None,
    actor: str = "manual",
) -> dict[str, float | str]:
    """Full revert: weights 100/0, canary retired, audit record appended.

    Returns a receipt {from_version, to_version, duration_ms}. Target
    duration for the whole function is < 60 s (TARGET; pure file ops here are
    milliseconds, the budget is nginx reload + registry calls added in week 4).
    Raises RollbackError when there is nothing to revert to — fail loudly
    rather than silently serving a broken canary.
    """
    from creditrisk.canary import write_weights  # local import: cycle guard

    t0 = time.perf_counter()
    state = load_state(state_path)
    if state.previous_production_version is None:
        raise RollbackError("no previous_production_version recorded; cannot roll back")
    failed = state.canary_version or "unknown-canary"
    write_weights(weights_path, prod_pct=100, canary_pct=0)
    state.history.append(
        StageRecord(
            ts=time.time(),
            action="rollback",
            model_version=failed,
            detail=f"reverted to {state.previous_production_version}; actor={actor}",
        )
    )
    state.history.append(
        StageRecord(ts=time.time(), action="retire", model_version=failed, detail="canary retired by rollback")
    )
    state.canary_version = None
    state.production_version = state.previous_production_version
    save_state(state_path, state)
    if trigger_path and trigger_path.exists():
        trigger_path.unlink()  # trigger consumed
    duration_ms = (time.perf_counter() - t0) * 1000
    receipt = {
        "from_version": failed,
        "to_version": state.production_version or "",
        "duration_ms": round(duration_ms, 1),
    }
    (state_path.parent / "last_rollback.json").write_text(json.dumps(receipt, indent=2))
    return receipt


def main() -> int:
    """CLI: `make rollback` entry point. `--simulate` seeds a bad-canary state."""
    import argparse

    from creditrisk.canary import write_weights

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--simulate", action="store_true", help="seed A/B state then roll back (drill)")
    args = ap.parse_args()
    state_path, weights_path = Path("deploy/state.json"), Path("deploy/nginx/weights.json")
    trigger_path = Path("artifacts/state/rollback_trigger.json")
    if args.simulate:
        save_state(
            state_path,
            DeployState(
                production_version="A",
                previous_production_version="A",
                canary_version="B",
                history=[StageRecord(ts=time.time(), action="canary", model_version="B", detail="25%")],
            ),
        )
        write_weights(weights_path, 75, 25)
        trigger_path.parent.mkdir(parents=True, exist_ok=True)
        trigger_path.write_text(json.dumps({"ts": time.time(), "reason": "simulated drift"}))
    receipt = execute_rollback(state_path, weights_path, trigger_path, actor="cli")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
