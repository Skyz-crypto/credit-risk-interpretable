import numpy as np
import pytest

from src.data.load_data import load_config
from src.rules.hard_rules import evaluate_hard_rules
from src.utils.financial import calculate_debt_to_income, monthly_loan_payment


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


def test_config_loads_from_any_folder(tmp_path, monkeypatch):
    expected = load_config()
    monkeypatch.chdir(tmp_path)
    assert load_config() == expected
