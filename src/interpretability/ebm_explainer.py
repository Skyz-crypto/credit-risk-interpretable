"""
Native explainability of the Explainable Boosting Machine (no SHAP needed).
"""
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier


def get_global_explanation(model: ExplainableBoostingClassifier):
    return model.explain_global(name="EBM - Global importance")


def get_local_explanation(model: ExplainableBoostingClassifier, X_instance: pd.DataFrame):
    return model.explain_local(X_instance, name="EBM - Individual explanation")


def export_feature_functions(model: ExplainableBoostingClassifier) -> dict:
    """Extracts the additive functions per variable (shape functions), useful
    to natively plot 'how each variable affects the score'."""
    global_exp = model.explain_global()
    data = global_exp.data()
    result = {}
    for i, name in enumerate(data["names"]):
        term_data = global_exp.data(i)
        result[name] = {
            "names": term_data.get("names"),
            "scores": term_data.get("scores"),
        }
    return result
