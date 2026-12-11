"""Canary weights are a contract: integers, non-negative, sum to 100, atomic writes."""
import json

import pytest

from creditrisk.canary import WeightsError, next_ramp_step, read_weights, validate_weights, write_weights


@pytest.mark.parametrize(("prod", "canary"), [(70, 25), (100, 1), (-5, 105), (50.0, 50.0)])
def test_invalid_weight_pairs_rejected(prod, canary) -> None:
    with pytest.raises(WeightsError):
        validate_weights(prod, canary)  # type: ignore[arg-type]


def test_ramp_ladder_order() -> None:
    assert next_ramp_step(0) == 5
    assert next_ramp_step(5) == 25
    assert next_ramp_step(25) == 100
    assert next_ramp_step(100) is None


def test_write_is_atomic_and_readable(tmp_path) -> None:
    path = tmp_path / "weights.json"
    write_weights(path, 95, 5)
    assert read_weights(path) == {"prod": 95, "canary": 5}
    assert not list(tmp_path.glob("*.tmp"))  # temp file replaced, not orphaned
    assert json.loads(path.read_text())["canary"] == 5
