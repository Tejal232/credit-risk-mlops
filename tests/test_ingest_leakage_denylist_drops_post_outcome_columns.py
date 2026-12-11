"""Recovery/payment fields postdate the outcome and must never reach features."""
import pandas as pd

from creditrisk.ingest import apply_leakage_denylist


def test_denylist_removes_post_outcome_columns_and_reports_them() -> None:
    df = pd.DataFrame(
        {
            "annual_income": [1],
            "recoveries": [1],           # leaking: realized after charge-off
            "last_pymnt_d": ["x"],       # leaking
            "loan_status": ["Charged Off"],  # the label itself
            "term": [36],
        }
    )
    clean, dropped = apply_leakage_denylist(df)
    assert {"recoveries", "last_pymnt_d", "loan_status"}.issubset(set(dropped))
    assert set(clean.columns) == {"annual_income", "term"}
