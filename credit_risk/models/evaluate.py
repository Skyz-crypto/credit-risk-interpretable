"""
Comparative evaluation of the three models: generates the table that goes
straight into the presentation (performance vs. interpretability trade-off).
"""
import numpy as np
import pandas as pd
from credit_risk.models.metrics import full_metrics_report, population_stability_index


def evaluate_model(
    model, X_val, X_test, y_test, model_name: str, cutoff: float = 0.5
) -> dict:
    """Metrics on the test set, plus the PSI of the score between validation
    and test. Validation is the reference because no model is fitted on it
    (XGBoost only uses it to decide when to stop): training scores are
    distorted by overfitting."""
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = full_metrics_report(y_test.values, y_prob, cutoff)
    metrics["psi"] = population_stability_index(model.predict_proba(X_val)[:, 1], y_prob)
    metrics["model"] = model_name
    return metrics


def build_cutoff_table(probabilities: dict, y_test, cutoffs) -> pd.DataFrame:
    """Approval rate and default rate among the approved for each cutoff: the
    trade-off behind the choice of cutoff. probabilities = {model: PD}."""
    y_test = np.asarray(y_test)
    rows = []
    for name, prob in probabilities.items():
        for cutoff in cutoffs:
            approved = prob < cutoff
            rows.append(
                {
                    "model": name,
                    "cutoff": cutoff,
                    "approval_rate": approved.mean(),
                    "default_rate_approved": y_test[approved].mean() if approved.any() else np.nan,
                    "defaults_rejected": (y_test[~approved] == 1).sum() / (y_test == 1).sum(),
                }
            )
    return pd.DataFrame(rows)


def build_comparison_table(results: list) -> pd.DataFrame:
    df = pd.DataFrame(results)
    interpretability_score = {
        "Logistic Regression (WOE)": "High",
        "EBM": "High",
        "XGBoost": "Medium (requires SHAP)",
    }
    df["interpretability"] = df["model"].map(interpretability_score)
    cols = ["model", "auc", "gini", "ks", "f1", "psi", "interpretability"]
    return df[cols].sort_values("auc", ascending=False).reset_index(drop=True)
