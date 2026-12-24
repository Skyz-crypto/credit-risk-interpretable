"""
High-performance model: XGBoost. It is explained post-hoc with SHAP
(see src/interpretability/shap_explainer.py).
"""
import joblib
import pandas as pd
from xgboost import XGBClassifier


def train_xgboost(X_train: pd.DataFrame, y_train: pd.Series, config: dict) -> XGBClassifier:
    params = config["models"]["xgboost"]
    model = XGBClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        random_state=config["project"]["seed"],
        eval_metric="auc",
    )
    model.fit(X_train, y_train)
    return model


def save_model(model, path: str):
    joblib.dump(model, path)
