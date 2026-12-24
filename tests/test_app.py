from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import src.data.load_data

APP_PATH = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


@pytest.fixture
def app(serving_config, monkeypatch):
    monkeypatch.setattr(src.data.load_data, "load_config", lambda: serving_config)
    st.cache_resource.clear()
    return AppTest.from_file(APP_PATH, default_timeout=60).run()


def _input(app, label):
    return next(widget for widget in app.number_input if widget.label == label)


def test_app_scores_an_application(app):
    app.button[0].click().run()
    assert not app.exception
    assert "Suggested decision" in [metric.label for metric in app.metric]


def test_zero_income_cannot_be_evaluated(app):
    _input(app, "Monthly income").set_value(0).run()
    assert not app.exception
    assert app.warning
    assert not app.button


def test_unaffordable_loan_is_rejected(app):
    _input(app, "Requested amount").set_value(900_000).run()
    app.button[0].click().run()
    assert "REJECTED by hard rules" in app.error[0].value
