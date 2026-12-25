import copy

import numpy as np
import pandas as pd
import pytest

from credit_risk.config import load_config
from credit_risk.models.train_logistic import train_logistic_regression
from credit_risk.scoring import SERVING_CONFIG, Scorer


@pytest.fixture(scope="module")
def scorer(serving_config):
    return Scorer(serving_config)


def test_policy_limits():
    config = load_config(SERVING_CONFIG)
    assert config["decision"]["cutoff"] == 0.14
    assert config["hard_rules"]["review_dti"] == 0.5
    assert config["hard_rules"]["max_dti"] == 0.8


@pytest.mark.parametrize(
    "changes, decision, stage",
    [
        ({}, "APPROVE", "model"),  # DTI 15%
        ({"other_monthly_debt": 3500}, "REVIEW", "model"),  # DTI 65%
        ({"other_monthly_debt": 5000}, "REJECT", "hard_rules"),  # DTI 90%
        # The review never rescues an application the model rejects.
        ({"other_monthly_debt": 3500, "num_late_90": 3, "credit_utilization": 1.2},
         "REJECT", "model"),
    ],
)
def test_decision_by_dti_and_risk(scorer, application, changes, decision, stage):
    result = scorer.score({**application, **changes})
    assert (result["decision"], result["stage"]) == (decision, stage)
    assert bool(result.get("review_reasons")) is (decision == "REVIEW")


def test_decision_changes_exactly_at_the_cutoff(scorer, serving_config, application):
    probability = scorer.score(application)["probability_of_default"]
    config = copy.deepcopy(serving_config)
    for cutoff, expected in [(probability, "REJECT"), (probability + 1e-9, "APPROVE")]:
        config["decision"]["cutoff"] = cutoff
        assert Scorer(config).score(application)["decision"] == expected


def test_contributions_add_up_to_the_probability(scorer, application):
    result = scorer.score(application)
    log_odds = result["base_value"] + sum(result["contributions"].values())
    assert 1 / (1 + np.exp(-log_odds)) == pytest.approx(result["probability_of_default"])


@pytest.mark.parametrize(
    "field, values, direction",
    [
        ("credit_utilization", [0, 0.2, 0.5, 0.8, 1.2], 1),
        ("num_late_30_59", [0, 1, 2, 5], 1),
        ("num_late_60_89", [0, 1, 2, 5], 1),
        ("num_late_90", [0, 1, 2, 5], 1),
        ("other_monthly_debt", [0, 500, 1000, 2000], 1),
        ("loan_amount", [1000, 10_000, 30_000, 60_000], 1),
        ("income_monthly", [4000, 6000, 9000, 20000], -1),
    ],
)
def test_risk_never_moves_in_the_wrong_direction(scorer, application, field, values, direction):
    results = [scorer.score({**application, field: value}) for value in values]
    probabilities = [r["probability_of_default"] for r in results if r["stage"] == "model"]
    assert len(probabilities) >= 3
    assert (np.diff(probabilities) * direction >= -1e-12).all()


def test_hard_rules_stop_before_the_model(scorer, application):
    result = scorer.score({**application, "loan_amount": 500_000})
    assert result["stage"] == "hard_rules"
    assert result["decision"] == "REJECT"
    assert "probability_of_default" not in result


def test_reversed_risk_direction_is_an_error(serving_config):
    # Higher WOE should mean lower risk; here it means higher risk.
    y = np.array([0, 1] * 50)
    X = pd.DataFrame({"num_late_90": np.where(y == 1, 1.0, -1.0)})
    with pytest.raises(ValueError, match="num_late_90"):
        train_logistic_regression(X, y, serving_config)


def test_missing_models_say_how_to_train_them(serving_config, tmp_path):
    config = copy.deepcopy(serving_config)
    config["paths"]["model_output_dir"] = str(tmp_path)
    with pytest.raises(FileNotFoundError, match="pipeline.py --config"):
        Scorer(config)
