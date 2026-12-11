"""Headline proof 2 (automated): rollback restores traffic, updates state, audits, consumes trigger."""
import json
from pathlib import Path
from time import time

import pytest

from creditrisk.canary import read_weights, write_weights
from creditrisk.rollback import DeployState, RollbackError, StageRecord, execute_rollback, load_state, save_state


def seeded(tmp_path: Path) -> tuple[Path, Path, Path]:
    state_path, weights_path = tmp_path / "state.json", tmp_path / "weights.json"
    trigger = tmp_path / "trigger.json"
    save_state(
        state_path,
        DeployState(
            production_version="B",
            previous_production_version="A",
            canary_version="B",
            history=[StageRecord(ts=time(), action="canary", model_version="B", detail="25%")],
        ),
    )
    write_weights(weights_path, 75, 25)
    trigger.write_text(json.dumps({"ts": time(), "reason": "critical PSI"}))
    return state_path, weights_path, trigger


def test_rollback_reverts_weights_to_100_prod_and_clears_trigger(tmp_path) -> None:
    state_path, weights_path, trigger = seeded(tmp_path)
    receipt = execute_rollback(state_path, weights_path, trigger, actor="test")
    assert read_weights(weights_path) == {"prod": 100, "canary": 0}
    assert receipt["to_version"] == "A" and receipt["from_version"] == "B"
    assert not trigger.exists()


def test_rollback_appends_audit_and_restores_previous_version(tmp_path) -> None:
    state_path, weights_path, trigger = seeded(tmp_path)
    execute_rollback(state_path, weights_path, trigger, actor="test")
    state = load_state(state_path)
    assert state.production_version == "A"
    actions = [r.action for r in state.history]
    assert "rollback" in actions and "retire" in actions


def test_rollback_with_no_previous_version_fails_loudly(tmp_path) -> None:
    state_path = tmp_path / "state.json"
    save_state(state_path, DeployState(production_version="A", previous_production_version=None))
    with pytest.raises(RollbackError):
        execute_rollback(state_path, tmp_path / "weights.json", None, actor="test")


def test_receipt_written_for_drill_measurement(tmp_path) -> None:
    state_path, weights_path, trigger = seeded(tmp_path)
    execute_rollback(state_path, weights_path, trigger, actor="test")
    receipt = json.loads((tmp_path / "last_rollback.json").read_text())
    assert receipt["duration_ms"] >= 0  # TARGET: full drill < 60 s including nginx/registry
