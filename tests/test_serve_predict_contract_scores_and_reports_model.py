"""Serving contract: /health identifies the model, /predict scores in [0,1] with audit fields."""
from fastapi.testclient import TestClient

from creditrisk.serve import create_app

client = TestClient(create_app())

PAYLOAD = {
    "annual_income": 80000,
    "dtiratio": 18.0,
    "loan_amount": 15000,
    "term_months": 36,
    "credit_history_years": 6,
    "revolving_line_util": 0.4,
    "num_inquiries_6m": 2,
    "age_band": "30_55",
    "gender": "F",
}


def test_health_reports_model_alias_and_version() -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model"] and body["alias"]


def test_predict_returns_bounded_score_and_decision_with_audit_fields() -> None:
    body = client.post("/predict", json=PAYLOAD).json()
    assert 0.0 <= body["pd_default"] <= 1.0
    assert isinstance(body["approved"], bool)
    assert body["approved"] == (body["pd_default"] < body["cutoff"])
    assert {"model_alias", "model_version"} <= set(body)


def test_predict_rejects_impossible_income() -> None:
    assert client.post("/predict", json={**PAYLOAD, "annual_income": -5}).status_code == 422


def test_higher_debt_ratio_scores_riskier_than_lower_monotonically() -> None:
    low = client.post("/predict", json={**PAYLOAD, "dtiratio": 8.0}).json()["pd_default"]
    high = client.post("/predict", json={**PAYLOAD, "dtiratio": 55.0}).json()["pd_default"]
    assert high > low
