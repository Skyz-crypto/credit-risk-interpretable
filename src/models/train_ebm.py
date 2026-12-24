"""
'Glass-box' model: Explainable Boosting Machine (InterpretML).
It usually matches the performance of classic gradient boosting while keeping
native per-variable interpretability (additive functions you can plot).
"""
import joblib
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier


def train_ebm(X_train: pd.DataFrame, y_train: pd.Series, config: dict) -> ExplainableBoostingClassifier:
    params = config["models"]["ebm"]
    model = ExplainableBoostingClassifier(
        interactions=params["interactions"],
        max_bins=params["max_bins"],
        random_state=config["project"]["seed"],
    )
    model.fit(X_train, y_train)
    return model


def save_model(model, path: str):
    joblib.dump(model, path)
