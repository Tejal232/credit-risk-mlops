"""Self-hosted Postgres feature store (Docker service `feature-db`).

Working already (SQLAlchemy core, so it runs against Postgres in compose or
sqlite for tests with zero setup):
- FeatureStore.init_schema: creates applications/features_v1/labels tables.
- FeatureStore.write_features / read_features: version-tagged wide-table IO.

What to implement (week 1-2):
- upsert_applications(df): idempotent load keyed on application id.
- point_in_time_join(applications, events, agg): aggregate event tables
  (Home Credit bureau/POS) with as_of <= application_date only. The
  as-of predicate is the whole correctness story; test it first.
- feature_list_hash(feature_names): stable hash logged to MLflow and checked
  at serve time (train/serve skew guard).
"""
from __future__ import annotations

import pandas as pd
from sqlalchemy import Column, Float, MetaData, String, Table, create_engine, select

metadata = MetaData()

FEATURES_V1 = Table(
    "features_v1",
    metadata,
    Column("row_id", String, primary_key=True),
    Column("feature_version", String, primary_key=True),
    Column("payload", String, nullable=False),  # JSON-encoded feature dict
)

LABELS = Table(
    "labels",
    metadata,
    Column("row_id", String, primary_key=True),
    Column("label", Float, nullable=True),  # NULL = not yet matured
)


class FeatureStore:
    """Thin storage layer; all MLflow/registry concerns live elsewhere."""

    def __init__(self, db_url: str) -> None:
        self._engine = create_engine(db_url)

    def init_schema(self) -> None:
        """Create tables if missing. Safe to call repeatedly."""
        metadata.create_all(self._engine)

    def write_features(self, df: pd.DataFrame, feature_version: str) -> int:
        """Persist each row as JSON under `feature_version`; returns row count.

        JSON payload (not columns) keeps the store schema-stable while the
        feature list iterates; the feature_list_hash in MLflow is the contract.
        """
        import json

        rows = [
            {"row_id": str(idx), "feature_version": feature_version, "payload": json.dumps(r)}
            for idx, r in df.to_dict(orient="index").items()
        ]
        with self._engine.begin() as conn:
            conn.execute(FEATURES_V1.delete().where(FEATURES_V1.c.feature_version == feature_version))
            if rows:
                conn.execute(FEATURES_V1.insert(), rows)
        return len(rows)

    def read_features(self, feature_version: str) -> pd.DataFrame:
        """Load a feature_version back into a DataFrame indexed by row_id."""
        import json

        with self._engine.connect() as conn:
            found = conn.execute(
                select(FEATURES_V1.c.row_id, FEATURES_V1.c.payload).where(
                    FEATURES_V1.c.feature_version == feature_version
                )
            ).all()
        data = {rid: json.loads(payload) for rid, payload in found}
        return pd.DataFrame.from_dict(data, orient="index")

    def write_labels(self, labels: pd.Series) -> int:
        """Append/mature labels (0.0, 1.0, or NaN for unmatured outcomes).

        Postgres uses ON CONFLICT DO NOTHING on the row_id PK; sqlite takes
        its equivalent INSERT OR IGNORE path.
        """
        rows = [{"row_id": str(i), "label": None if pd.isna(v) else float(v)} for i, v in labels.items()]
        if not rows:
            return 0
        with self._engine.begin() as conn:
            if self._engine.dialect.name == "postgresql":
                from sqlalchemy.dialects.postgresql import insert as pg_insert

                stmt = pg_insert(LABELS).on_conflict_do_nothing(index_elements=["row_id"])
            else:
                from sqlalchemy.dialects.sqlite import insert as sqlite_insert

                stmt = sqlite_insert(LABELS).on_conflict_do_nothing(index_elements=["row_id"])
            conn.execute(stmt, rows)
        return len(rows)


def default_store() -> FeatureStore:
    """Store wired to config (compose Postgres or local sqlite file)."""
    from creditrisk.config import get_settings

    return FeatureStore(get_settings().feature_db_url)


def feature_list_hash(feature_names: list[str]) -> str:
    """Order-sensitive sha256 over the feature contract; logged + served-checked."""
    import hashlib

    return hashlib.sha256("|".join(sorted(feature_names)).encode()).hexdigest()[:16]
