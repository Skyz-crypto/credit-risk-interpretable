import json
from typing import get_args

import pytest
from fastapi.testclient import TestClient

import api.main
from api.schemas import ClientRequest

VALID_CLIENT = {
    "age": 35,
    "income_monthly": 15000,
    "credit_utilization": 0.4,
    "months_employed": 24,
    "num_open_credit_lines": 3,
    "num_delinquencies_2y": 0,
    "loan_amount": 50000,
    "loan_term_months": 36,
    "employment_type": "salaried",
    "loan_purpose": "consumer",
    "home_ownership": "rent",
}


@pytest.fixture
def client(serving_config, monkeypatch):
    monkeypatch.setattr(api.main, "load_config", lambda: serving_config)
    with TestClient(api.main.app, raise_server_exceptions=False) as test_client:
        yield test_client


def test_valid_client_is_scored(client):
    response = client.post("/score", json=VALID_CLIENT)
    assert response.status_code == 200
    body = response.json()
    assert body["stage"] == "model"
    assert body["decision"] == ("REJECT" if body["probability_of_default"] >= 0.5 else "APPROVE")
    assert len(body["top_contributions"]) == 5


def test_unaffordable_loan_is_rejected_by_hard_rules(client):
    body = client.post("/score", json={**VALID_CLIENT, "loan_amount": 5_000_000}).json()
    assert body["decision"] == "REJECT"
    assert body["stage"] == "hard_rules"
    assert body["probability_of_default"] is None


@pytest.mark.parametrize(
    "field, value",
    [
        ("loan_term_months", 0),
        ("loan_term_months", -12),
        ("loan_term_months", 61),
        ("employment_type", "Unemployed"),
        ("employment_type", "desempleado"),
        ("loan_purpose", "xyz"),
        ("home_ownership", ""),
        ("income_monthly", 0),
        ("age", 17),
    ],
)
def test_invalid_input_returns_422(client, field, value):
    response = client.post("/score", json={**VALID_CLIENT, field: value})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]


def test_infinite_income_returns_422(client):
    # json.dumps writes it as Infinity, which the server's parser accepts.
    body = json.dumps({**VALID_CLIENT, "income_monthly": float("inf")})
    response = client.post("/score", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


@pytest.mark.parametrize("column", ["employment_type", "loan_purpose", "home_ownership"])
def test_accepted_categories_match_the_training_data(raw_data, column):
    accepted = get_args(ClientRequest.model_fields[column].annotation)
    assert set(accepted) == set(raw_data[column])


def test_outliers_are_clipped_like_in_training(client, trained):
    """A value beyond the training limits scores the same as the limit."""
    limit = trained.preprocessor.upper_["income_monthly"]
    at_limit = client.post("/score", json={**VALID_CLIENT, "income_monthly": limit}).json()
    encoded = api.main._encode_client(
        api.main._build_client_frame(ClientRequest(**{**VALID_CLIENT, "income_monthly": limit * 100}))
    )
    assert at_limit["stage"] == "model"
    assert encoded["income_monthly"].iloc[0] == limit
