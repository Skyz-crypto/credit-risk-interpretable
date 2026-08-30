"""
Explicabilidad nativa del Explainable Boosting Machine (sin necesidad de SHAP).
"""
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier


def get_global_explanation(model: ExplainableBoostingClassifier):
    return model.explain_global(name="EBM - Importancia global")


def get_local_explanation(model: ExplainableBoostingClassifier, X_instance: pd.DataFrame):
    return model.explain_local(X_instance, name="EBM - Explicacion individual")


def export_feature_functions(model: ExplainableBoostingClassifier) -> dict:
    """Extrae las funciones aditivas por variable (shape functions),
    utiles para graficar 'como afecta cada variable al score' de forma nativa."""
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
