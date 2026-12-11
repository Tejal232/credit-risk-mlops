"""Splits must be date-ordered with disjoint windows (no future leakage into train)."""
from datetime import date

import pandas as pd

from creditrisk.ingest import SplitBounds, chronological_split


def make_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "origination_date": pd.to_datetime(["2015-06-01", "2017-06-01", "2019-06-01"]),
            "x": [1, 2, 3],
        }
    )


def test_loans_land_only_in_their_date_window() -> None:
    bounds = SplitBounds(
        train=(date(2012, 1, 1), date(2016, 1, 1)),
        valid=(date(2016, 1, 1), date(2018, 1, 1)),
        test=(date(2018, 1, 1), date(2021, 1, 1)),
    )
    out = chronological_split(make_frame(), "origination_date", bounds)
    assert out["train"]["x"].tolist() == [1]
    assert out["valid"]["x"].tolist() == [2]
    assert out["test"]["x"].tolist() == [3]
