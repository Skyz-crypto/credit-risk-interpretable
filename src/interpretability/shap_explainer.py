"""
Explicabilidad post-hoc para el modelo XGBoost usando SHAP.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap


def compute_shap_values(model, X: pd.DataFrame):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)
    return explainer, shap_values


def plot_global_summary(shap_values, X: pd.DataFrame, output_path: str):
    plt.figure()
    shap.summary_plot(shap_values, X, show=False)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close()


def plot_local_waterfall(shap_values, instance_index: int, output_path: str):
    """Explica UNA decision individual: 'por que se rechazo a este cliente'."""
    plt.figure()
    shap.plots.waterfall(shap_values[instance_index], show=False)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close()


def explain_single_client(explainer, model, client_row: pd.DataFrame) -> dict:
    """Regresa la explicacion de un cliente en formato JSON-friendly,
    usado por la API y el dashboard de Streamlit."""
    shap_values = explainer(client_row)
    contributions = dict(zip(client_row.columns, shap_values.values[0].tolist()))
    contributions_sorted = dict(
        sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)
    )
    return {
        "base_value": float(shap_values.base_values[0]),
        "prediction": float(model.predict_proba(client_row)[:, 1][0]),
        "contributions": contributions_sorted,
    }
