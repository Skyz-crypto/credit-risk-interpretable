"""
Native explainability of the Explainable Boosting Machine (no SHAP needed).
"""
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier


def get_global_importance(model: ExplainableBoostingClassifier) -> pd.DataFrame:
    """Importance of each term (variable or interaction) in the EBM."""
    data = model.explain_global().data()
    return (
        pd.DataFrame({"term": data["names"], "importance": data["scores"]})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def get_shape_functions(model: ExplainableBoostingClassifier) -> pd.DataFrame:
    """Extracts the additive function of each variable: how much every range
    of values adds to the score (log-odds of default). Interactions are left
    out because they depend on two variables."""
    global_exp = model.explain_global()
    rows = []
    for i, name in enumerate(global_exp.data()["names"]):
        term = global_exp.data(i)
        if term["type"] != "univariate":
            continue
        edges = term["names"]
        for start, end, score in zip(edges[:-1], edges[1:], term["scores"]):
            rows.append({"variable": name, "from": start, "to": end, "score": score})
    return pd.DataFrame(rows)
