"""Labeling must map terminal statuses and refuse to label immature loans."""
import numpy as np
import pandas as pd

from creditrisk.ingest import label_lending_club


def test_charged_off_and_default_become_positive_and_fully_paid_negative() -> None:
    statuses = pd.Series(["Charged Off", "Default", "Late (31-120 days)", "Fully Paid"])
    labels = label_lending_club(statuses)
    assert labels.tolist() == [1.0, 1.0, 1.0, 0.0]


def test_current_loans_stay_unlabeled_instead_of_being_silently_negative() -> None:
    # The classic trap: treating Current as 0. It must be NaN (excluded).
    statuses = pd.Series(["Current", "Fully Paid", "Charged Off"])
    labels = label_lending_club(statuses)
    assert np.isnan(labels.iloc[0])
    assert labels.iloc[1] == 0.0 and labels.iloc[2] == 1.0
