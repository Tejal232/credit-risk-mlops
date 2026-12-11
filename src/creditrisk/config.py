"""Central configuration loaded from environment / .env.

Working already: everything. Extend by adding fields; pydantic-settings keeps
.env and OS env in sync. Secrets are never defaults.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Tracking / registry
    mlflow_tracking_uri: str = "http://mlflow:5000"
    mlflow_experiment_name: str = "credit-risk-default"
    creditrisk_model_alias: str = "production"
    creditrisk_model_uri: str | None = None

    # Storage locations
    data_raw_dir: Path = Path("data/raw")
    data_processed_dir: Path = Path("data/processed")
    reference_dir: Path = Path("artifacts/reference")
    weights_path: Path = Path("deploy/nginx/weights.json")
    state_path: Path = Path("deploy/state.json")
    alerts_path: Path = Path("logs/alerts.jsonl")

    # Serving
    cutoff: float = 0.28

    # Feature store
    feature_db_url: str = "sqlite:///./credit_features.db"


@lru_cache
def get_settings() -> Settings:
    """Process-wide cached settings. Call get_settings.cache_clear() in tests."""
    return Settings()
