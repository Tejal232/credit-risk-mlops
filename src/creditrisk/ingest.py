"""Data ingestion, labeling, and split contracts.

What is already working here (use it, don't rewrite it):
- label_lending_club: deterministic loan_status -> {0,1,NaN(unmatured)} mapping.
- apply_leakage_denylist: drops post-outcome columns that cause label leakage.
- chronological_split: date-ordered train/valid/test with no shuffling.

What to implement in week 1:
- load_raw(name, path): readers for the four datasets returning a normalized
  DataFrame with the columns named in CANONICAL_COLUMNS.
- build_vintages(df): add an origination-quarter column used as the drift axis.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

# Terminal Lending Club statuses (label known). All others are treated as
# immature/unknown and labeled NaN so they can be excluded from training.
DEFAULT_STATUSES: frozenset[str] = frozenset(
    {"Charged Off", "Default", "Late (31-120 days)"}
)
PAID_STATUSES: frozenset[str] = frozenset({"Fully Paid"})

# Post-outcome fields: populated after the default event, useless or leaking
# as features. Denylist, not allowlist, keeps iteration fast at this stage.
LEAKAGE_DENYLIST: frozenset[str] = frozenset(
    {
        "recoveries",
        "collection_recovery_fee",
        "last_pymnt_d",
        "last_pymnt_amnt",
        "last_credit_pull_d",
        "next_pymnt_d",
        "total_rec_int",
        "total_rec_prncp",
        "total_rec_rev",
        "out_prncp_inv",
        "loan_status",
        "policy_code",
        "id",
        "member_id",
        "url",
        "desc",
        "title",
        "emp_title",
    }
)


@dataclass(frozen=True)
class SplitBounds:
    """Inclusive lower / exclusive upper origination dates per split."""

    train: tuple[date, date]
    valid: tuple[date, date]
    test: tuple[date, date]

    def window(self, name: str) -> tuple[date, date]:
        bounds = {"train": self.train, "valid": self.valid, "test": self.test}
        try:
            return bounds[name]
        except KeyError as exc:  # pragma: no cover - defensive
            raise ValueError(f"unknown split {name!r}") from exc


@dataclass
class IngestReport:
    """Counts captured during ingest; logged to MLflow as params."""

    rows_raw: int = 0
    rows_labeled: int = 0
    rows_unmatured: int = 0
    dropped_columns: list[str] = field(default_factory=list)
    default_rate: float = float("nan")

    def as_params(self) -> dict[str, str | int | float]:
        return {
            "rows_raw": self.rows_raw,
            "rows_labeled": self.rows_labeled,
            "rows_unmatured": self.rows_unmatured,
            "default_rate": self.default_rate,
            "n_dropped_columns": len(self.dropped_columns),
        }


def label_lending_club(loan_status: pd.Series) -> pd.Series:
    """Map Lending Club `loan_status` to binary default labels.

    Returns 1.0 for DEFAULT_STATUSES, 0.0 for PAID_STATUSES, NaN otherwise.
    NaN rows must be excluded before training (no terminal outcome yet).
    """
    labels = pd.Series(pd.NA, index=loan_status.index, dtype="Float64")
    labels[loan_status.isin(DEFAULT_STATUSES)] = 1.0
    labels[loan_status.isin(PAID_STATUSES)] = 0.0
    return labels.astype("float64")


def apply_leakage_denylist(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Drop denylisted columns; return (clean_df, dropped_column_names)."""
    dropped = sorted(c for c in df.columns if c in LEAKAGE_DENYLIST)
    return df.drop(columns=dropped), dropped


def chronological_split(
    df: pd.DataFrame,
    date_col: str,
    bounds: SplitBounds,
) -> dict[str, pd.DataFrame]:
    """Split by origination date bounds. No shuffling, ever.

    Assumes `df[date_col]` is datetime-like. Overlap between windows is a
    caller bug; this function does not deduplicate on purpose (the split
    dates are disjoint by construction when bounds are well-formed).
    """
    dt = pd.to_datetime(df[date_col])
    out: dict[str, pd.DataFrame] = {}
    for name in ("train", "valid", "test"):
        lo, hi = pd.Timestamp(bounds.window(name)[0]), pd.Timestamp(bounds.window(name)[1])
        out[name] = df[(dt >= lo) & (dt < hi)].copy()
    return out


def default_rate(labels: Iterable[float]) -> float:
    """Mean of 0/1 labels, NaN-excluded. Used in ingest reports and parity logs."""
    series = pd.Series(list(labels), dtype="float64").dropna()
    return float(series.mean()) if len(series) else float("nan")
