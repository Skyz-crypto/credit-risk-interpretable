import joblib
import numpy as np
import pytest

from src.features.build_features import get_information_value_table
from src.interpretability.ebm_explainer import get_global_importance, get_shape_functions
from src.interpretability.shap_explainer import compute_shap_values, explain_single_client
from src.models.evaluate import build_comparison_table, evaluate_model
from src.models.train_logistic import coefficients_to_scorecard

MODEL_NAMES = ["logistic", "ebm", "xgboost"]


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_probabilities_are_valid(trained, name):
    model, X_test = trained.models[name]
    prob = model.predict_proba(X_test)[:, 1]
    assert len(prob) == len(X_test)
    assert np.isfinite(prob).all()
    assert ((prob >= 0) & (prob <= 1)).all()


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_ranks_risk_better_than_chance(trained, name):
    model, X_test = trained.models[name]
    assert evaluate_model(model, trained.X_val[name], X_test, trained.y_test, name)["auc"] > 0.6


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_average_pd_is_close_to_observed_default_rate(trained, name):
    model, X_test = trained.models[name]
    mean_pd = model.predict_proba(X_test)[:, 1].mean()
    assert mean_pd == pytest.approx(trained.y_test.mean(), abs=0.05)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_saved_model_gives_same_predictions(trained, name, tmp_path):
    model, X_test = trained.models[name]
    joblib.dump(model, tmp_path / "model.joblib")
    reloaded = joblib.load(tmp_path / "model.joblib")
    np.testing.assert_allclose(reloaded.predict_proba(X_test), model.predict_proba(X_test))


def test_saved_binning_loads(trained, tmp_path):
    joblib.dump(trained.binning, tmp_path / "binning.joblib")
    joblib.load(tmp_path / "binning.joblib")


def test_protected_attributes_are_not_model_inputs(trained, config):
    for _, X_test in trained.models.values():
        for attribute in config["features"]["protected_attributes"]:
            assert not [c for c in X_test.columns if c.startswith(attribute)]


def test_shap_contributions_add_up_to_the_prediction(trained):
    model, X_test = trained.models["xgboost"]
    explainer, _ = compute_shap_values(model, X_test.head(1))
    result = explain_single_client(explainer, model, X_test.head(1))
    log_odds = result["base_value"] + sum(result["contributions"].values())
    assert 1 / (1 + np.exp(-log_odds)) == pytest.approx(result["prediction"], abs=1e-3)


def test_comparison_table_is_sorted_by_auc(trained):
    names = {"logistic": "Logistic Regression (WOE)", "ebm": "EBM", "xgboost": "XGBoost"}
    results = [
        evaluate_model(model, trained.X_val[key], X_test, trained.y_test, names[key])
        for key, (model, X_test) in trained.models.items()
    ]
    table = build_comparison_table(results)
    assert table["auc"].is_monotonic_decreasing
    assert table["interpretability"].notna().all()
    assert (table["psi"] >= 0).all()


def test_scorecard_reproduces_the_logistic_model(trained):
    """base_points + points * WOE must equal 600 + factor * log-odds of paying."""
    model, X_test = trained.models["logistic"]
    card = coefficients_to_scorecard(model, list(X_test.columns)).set_index("variable")
    points = card["points_per_woe_unit"][X_test.columns].to_numpy()
    score = card["base_points"].iloc[0] + X_test.to_numpy() @ points
    expected = 600 - 20 / np.log(2) * model.decision_function(X_test)
    np.testing.assert_allclose(score, expected, rtol=1e-5)


def test_ebm_reports_cover_the_model_variables(trained):
    model, X_test = trained.models["ebm"]
    assert set(X_test.columns) <= set(get_global_importance(model)["term"])
    shapes = get_shape_functions(model)
    assert set(shapes["variable"]) == set(X_test.columns)
    assert np.isfinite(shapes["score"]).all()


def test_iv_table_is_labeled_and_sorted(trained):
    table = get_information_value_table(trained.binning)
    assert table["iv"].is_monotonic_decreasing
    assert not table["interpretation"].eq("N/A").any()
