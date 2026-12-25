"""
Post-hoc explainability for the XGBoost model using SHAP.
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
    """Explains ONE individual decision: 'why was this client rejected'."""
    plt.figure()
    shap.plots.waterfall(shap_values[instance_index], show=False)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close()
