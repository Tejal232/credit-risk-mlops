"""The stage graph is law: no skipping, no resurrection from Retired."""
import pytest

from creditrisk.registry import TransitionError, validate_transition


@pytest.mark.parametrize(
    ("current", "new"),
    [
        ("None", "Canary"),        # no skipping Staging
        ("None", "Production"),    # evergreen mistake
        ("Staging", "Production"), # must observe a canary window first
        ("Retired", "Production"), # rolled-back versions never return
        ("Production", "Canary"),  # no downgrade loops
    ],
)
def test_illegal_transitions_raise(current: str, new: str) -> None:
    with pytest.raises(TransitionError):
        validate_transition(current, new)


@pytest.mark.parametrize(
    ("current", "new"),
    [("None", "Staging"), ("Staging", "Canary"), ("Canary", "Production"), ("Canary", "Retired")],
)
def test_legal_transitions_pass(current: str, new: str) -> None:
    validate_transition(current, new)
