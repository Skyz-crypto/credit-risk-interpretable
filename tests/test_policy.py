import numpy as np
import pytest

from credit_risk.config import load_config
from credit_risk.policy.rules import evaluate_hard_rules, manual_review_reasons
from credit_risk.policy.dti import calculate_debt_to_income, monthly_loan_payment


def test_monthly_payment_known_value():
    # 10,000 at 12% a year over 12 months: standard amortization table value.
    assert monthly_loan_payment(10_000, 12, 0.12) == pytest.approx(888.49, abs=0.01)


def test_dti_includes_existing_debt():
    without_debt = calculate_debt_to_income(10_000, 50_000, 36)
    assert calculate_debt_to_income(10_000, 50_000, 36, 1_000) == pytest.approx(without_debt + 0.1)


@pytest.mark.parametrize("term", [0, -12, np.array([12, 0])])
def test_invalid_term_raises(term):
    with pytest.raises(ValueError, match="loan_term_months"):
        monthly_loan_payment(50_000, term)


@pytest.mark.parametrize("income", [0, -1])
def test_invalid_income_raises(income):
    with pytest.raises(ValueError, match="income_monthly"):
        calculate_debt_to_income(income, 50_000, 36)


@pytest.mark.parametrize(
    "dti, age, expected_reasons",
    [(0.5, 18, 0), (0.51, 18, 1), (0.5, 17, 1), (0.51, 17, 2)],
)
def test_hard_rule_limits(dti, age, expected_reasons):
    config = {"hard_rules": {"max_dti": 0.5, "min_age": 18}}
    assert len(evaluate_hard_rules({"debt_to_income": dti, "age": age}, config)) == expected_reasons


@pytest.mark.parametrize("dti, needs_review", [(0.5, False), (0.51, True), (0.8, True)])
def test_manual_review_limit(dti, needs_review):
    config = {"hard_rules": {"review_dti": 0.5, "max_dti": 0.8, "min_age": 18}}
    client = {"debt_to_income": dti, "age": 30}
    assert not evaluate_hard_rules(client, config)
    assert bool(manual_review_reasons(client, config)) is needs_review


def test_without_review_limit_nothing_goes_to_review():
    config = {"hard_rules": {"max_dti": 0.5, "min_age": 18}}
    assert manual_review_reasons({"debt_to_income": 0.49}, config) == []


def test_config_loads_from_any_folder(tmp_path, monkeypatch):
    expected = load_config()
    monkeypatch.chdir(tmp_path)
    assert load_config() == expected
