import json

import pytest
from fastapi.testclient import TestClient

import api.main
from credit_risk.scoring import Scorer


@pytest.fixture
def client(serving_config, monkeypatch):
    monkeypatch.setattr(api.main, "load_config", lambda *args: serving_config)
    with TestClient(api.main.app, raise_server_exceptions=False) as test_client:
        yield test_client


def test_valid_client_is_scored(client, serving_config, application):
    response = client.post("/score", json=application)
    assert response.status_code == 200
    body = response.json()
    assert body["stage"] == "model"
    expected = Scorer(serving_config).score(application)
    assert body["probability_of_default"] == pytest.approx(expected["probability_of_default"])
    assert body["decision"] == ("REJECT" if body["probability_of_default"] >= 0.14 else "APPROVE")
    assert len(body["top_contributions"]) == 5


def test_high_dti_goes_to_manual_review(client, application):
    body = client.post("/score", json={**application, "other_monthly_debt": 3500}).json()
    assert body["decision"] == "REVIEW"
    assert "DTI" in body["review_reasons"][0]
    assert body["probability_of_default"] < 0.14


def test_unaffordable_loan_is_rejected_by_hard_rules(client, application):
    body = client.post("/score", json={**application, "loan_amount": 5_000_000}).json()
    assert body["decision"] == "REJECT"
    assert body["stage"] == "hard_rules"
    assert body["probability_of_default"] is None


@pytest.mark.parametrize(
    "field, value",
    [
        ("loan_term_months", 0),
        ("loan_term_months", -12),
        ("loan_term_months", 61),
        ("credit_utilization", -0.1),
        ("credit_utilization", 11),
        ("num_late_90", -1),
        ("other_monthly_debt", -1),
        ("income_monthly", 0),
        ("age", 17),
        ("employment_type", "salaried"),  # a field of the old version
    ],
)
def test_invalid_input_returns_422(client, application, field, value):
    response = client.post("/score", json={**application, field: value})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]


def test_existing_debt_is_required(client, application):
    del application["other_monthly_debt"]
    assert client.post("/score", json=application).status_code == 422


def test_infinite_income_returns_422(client, application):
    # json.dumps writes it as Infinity, which the server's parser accepts.
    body = json.dumps({**application, "income_monthly": float("inf")})
    response = client.post("/score", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_outliers_are_clipped_like_in_training(client, application):
    """A value beyond the training limits scores the same as the limit."""
    limit = float(api.main.scorer.preprocessor.upper_["num_late_90"])
    scores = [
        client.post("/score", json={**application, "num_late_90": n}).json()
        for n in (int(limit), 98)
    ]
    assert scores[0]["probability_of_default"] == scores[1]["probability_of_default"]
