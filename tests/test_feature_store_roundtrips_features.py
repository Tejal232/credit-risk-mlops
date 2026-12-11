"""Feature store round-trip: write then read the same version-tagged wide table."""
import pandas as pd

from creditrisk.feature_store import FeatureStore, feature_list_hash


def test_write_then_read_roundtrips_values() -> None:
    store = FeatureStore("sqlite:///:memory:")
    store.init_schema()
    df = pd.DataFrame(
        {"dtiratio": [12.5, 30.1], "annual_income": [50000, 90000]},
        index=["app-1", "app-2"],
    )
    n = store.write_features(df, feature_version="v1")
    assert n == 2
    back = store.read_features("v1")
    assert back.loc["app-2", "dtiratio"] == 30.1


def test_rewriting_a_version_replaces_rather_than_duplicates() -> None:
    store = FeatureStore("sqlite:///:memory:")
    store.init_schema()
    store.write_features(pd.DataFrame({"x": [1]}, index=["a"]), "v1")
    store.write_features(pd.DataFrame({"x": [2]}, index=["a"]), "v1")
    assert store.read_features("v1").loc["a", "x"] == 2


def test_feature_list_hash_ignores_order_but_not_membership() -> None:
    assert feature_list_hash(["b", "a"]) == feature_list_hash(["a", "b"])
    assert feature_list_hash(["a"]) != feature_list_hash(["a", "b"])
