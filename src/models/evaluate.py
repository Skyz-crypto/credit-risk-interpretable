"""
Evaluacion comparativa de los tres modelos: genera la tabla que va
directo a la presentacion (trade-off desempeno vs. interpretabilidad).
"""
import pandas as pd
from src.utils.metrics import full_metrics_report


def evaluate_model(model, X_test, y_test, model_name: str) -> dict:
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = full_metrics_report(y_test.values, y_prob)
    metrics["modelo"] = model_name
    return metrics


def build_comparison_table(results: list) -> pd.DataFrame:
    df = pd.DataFrame(results)
    interpretability_score = {
        "Regresion Logistica (WOE)": "Alta",
        "EBM": "Alta",
        "XGBoost": "Media (requiere SHAP)",
    }
    df["interpretabilidad"] = df["modelo"].map(interpretability_score)
    cols = ["modelo", "auc", "gini", "ks", "f1", "interpretabilidad"]
    return df[cols].sort_values("auc", ascending=False).reset_index(drop=True)
