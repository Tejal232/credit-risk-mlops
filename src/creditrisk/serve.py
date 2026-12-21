"""FastAPI scoring service (runs as prod and canary containers behind nginx).

Working already:
- Pydantic request/response contract with audit fields (model_alias, version).
- HeuristicScorer: deterministic logistic fallback so containers boot and
  /health passes before any model is registered (CI smoke + dev loop).
- create_app() wiring: /health, /predict, /metrics (drift gauges from disk).

What to implement (week 3):
- load_registered_model(uri_or_alias): fetch via mlflow.pyfunc from the
  registry alias in config; replace HeuristicScorer when present; log the
  resolved version into state on boot.
- feature fetch from Postgres feature store when the request carries only
  an application id (thin-request mode).
"""
from __future__ import annotations

import contextlib
import json
import math
import os
from pathlib import Path
from typing import Any, Protocol

from fastapi import FastAPI
from pydantic import BaseModel, Field


class ApplicationIn(BaseModel):
    """Representative subset of model-ready features (contract test pins names)."""

    annual_income: float = Field(ge=0)
    dtiratio: float = Field(ge=0, le=200)  # debt-to-income percent
    loan_amount: float = Field(ge=0)
    term_months: int = Field(default=36, ge=1, le=84)
    credit_history_years: float = Field(default=0.0, ge=0)
    revolving_line_util: float = Field(default=0.0, ge=0, le=1)
    num_inquiries_6m: int = Field(default=0, ge=0)
    age_band: str = Field(default="unknown", pattern="^(under_30|30_55|over_55|unknown)$")
    gender: str = Field(default="unknown", pattern="^(M|F|unknown)$")


class ScoreOut(BaseModel):
    pd_default: float = Field(ge=0, le=1, description="predicted default probability")
    approved: bool
    cutoff: float
    model_alias: str
    model_version: str


class Scorer(Protocol):
    def score(self, app: ApplicationIn) -> float: ...
    version: str


class HeuristicScorer:
    """Deterministic hand-tuned logistic on 4 ratios. NOT for real decisions;
    it exists so the serving contract, canary plumbing, and CI run end-to-end
    before week-2 models exist."""

    version = "heuristic-v0"

    def score(self, app: ApplicationIn) -> float:
        z = (
            -2.2
            + 2.0 * app.dtiratio / 100.0
            + 1.2 * app.revolving_line_util
            + 0.8 * math.log1p(app.loan_amount / max(app.annual_income, 1.0))
            + 0.1 * min(app.num_inquiries_6m, 10) / 10.0
            - 0.9 * min(app.credit_history_years, 20) / 20.0
        )
        return 1.0 / (1.0 + math.exp(-z))


def _load_scorer() -> tuple[Scorer, str]:
    alias = os.getenv("CREDITRISK_MODEL_ALIAS", "production")
    uri = os.getenv("CREDITRISK_MODEL_URI")
    if uri:
        with contextlib.suppress(ImportError):
            # week-3 path: mlflow.pyfunc.load_model(uri); keep import lazy
            from mlflow.pyfunc import load_model  # noqa: F401, PLC0415

            # Implement: wrap loaded pyfunc in a Scorer adapter.
    return HeuristicScorer(), alias


def create_app(state_dir: Path | None = None) -> FastAPI:
    """App factory. state_dir holds drift gauges written by creditrisk.drift."""
    scorer, alias = _load_scorer()
    cutoff = float(os.getenv("CREDITRISK_CUTOFF", "0.28"))
    gauges_path = (state_dir or Path("artifacts/state")) / "gauges.json"
    app = FastAPI(title="credit-risk-scorer", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model": scorer.version, "alias": alias}

    @app.post("/predict", response_model=ScoreOut)
    def predict(payload: ApplicationIn) -> ScoreOut:
        p = scorer.score(payload)
        return ScoreOut(
            pd_default=round(p, 6),
            approved=p < cutoff,
            cutoff=cutoff,
            model_alias=alias,
            model_version=scorer.version,
        )

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        if gauges_path.exists():
            return json.loads(gauges_path.read_text())
        return {"psi_score": 0.0, "alerts_total": 0, "note": "no drift gauges written yet"}

    return app


app = create_app()
