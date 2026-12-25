from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import credit_risk.config
from credit_risk.scoring import Scorer

APP_PATH = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


@pytest.fixture
def app(serving_config, monkeypatch):
    monkeypatch.setattr(credit_risk.config, "load_config", lambda *args: serving_config)
    st.cache_resource.clear()
    return AppTest.from_file(APP_PATH, default_timeout=60).run()


def _input(app, label):
    return next(widget for widget in app.number_input if widget.label == label)


def test_app_shows_the_same_score_as_the_scorer(app, serving_config):
    app.button[0].click().run()
    assert not app.exception
    metrics = {metric.label: metric.value for metric in app.metric}
    # The default values of the form.
    expected = Scorer(serving_config).score(
        {
            "age": 35, "income_monthly": 5000, "other_monthly_debt": 1000,
            "credit_utilization": 0.3, "num_late_30_59": 0, "num_late_60_89": 0,
            "num_late_90": 0, "num_open_credit_lines": 5, "num_real_estate_loans": 1,
            "num_dependents": 0, "loan_amount": 10000, "loan_term_months": 36,
        }
    )
    assert metrics["Probability of default"] == f"{expected['probability_of_default']:.1%}"
    assert metrics["Rejected from"] == "14%"
    assert metrics["Suggested decision"] == expected["decision"]


def test_zero_income_cannot_be_evaluated(app):
    _input(app, "Monthly income").set_value(0).run()
    assert not app.exception
    assert app.warning
    assert not app.button


def test_high_dti_shows_manual_review(app):
    _input(app, "Existing monthly debt (mortgage, loans, cards)").set_value(2500).run()
    app.button[0].click().run()
    assert not app.exception
    assert {m.label: m.value for m in app.metric}["Suggested decision"] == "REVIEW"
    assert "Manual review required" in app.warning[0].value


def test_unaffordable_loan_is_rejected(app):
    _input(app, "Requested amount").set_value(900_000).run()
    app.button[0].click().run()
    assert "REJECTED by hard rules" in app.error[0].value
