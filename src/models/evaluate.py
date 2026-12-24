"""
Comparative evaluation of the three models: generates the table that goes
straight into the presentation (performance vs. interpretability trade-off).
"""
import pandas as pd
from src.utils.metrics import full_metrics_report


def evaluate_model(model, X_test, y_test, model_name: str) -> dict:
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = full_metrics_report(y_test.values, y_prob)
    metrics["model"] = model_name
    return metrics


def build_comparison_table(results: list) -> pd.DataFrame:
    df = pd.DataFrame(results)
    interpretability_score = {
        "Logistic Regression (WOE)": "High",
        "EBM": "High",
        "XGBoost": "Medium (requires SHAP)",
    }
    df["interpretability"] = df["model"].map(interpretability_score)
    cols = ["model", "auc", "gini", "ks", "f1", "interpretability"]
    return df[cols].sort_values("auc", ascending=False).reset_index(drop=True)
