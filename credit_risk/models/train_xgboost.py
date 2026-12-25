"""
High-performance model: XGBoost. It is explained post-hoc with SHAP
(see credit_risk/interpretability/shap_explainer.py).

Two limits keep it from learning noise:
- Early stopping: it stops adding trees when validation stops improving.
- Monotonic constraints: risk can only move in the direction that makes
  credit sense (e.g. more utilization can never lower the risk).
"""
import pandas as pd
from xgboost import XGBClassifier


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    config: dict,
) -> XGBClassifier:
    params = config["models"]["xgboost"]
    constraints = config["monotone_constraints"]
    unknown = set(constraints) - set(X_train.columns)
    if unknown:
        raise ValueError(f"monotone_constraints has unknown columns: {sorted(unknown)}")

    model = XGBClassifier(
        n_estimators=params["n_estimators"],
        early_stopping_rounds=params["early_stopping_rounds"],
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        monotone_constraints=constraints,
        random_state=config["project"]["seed"],
        eval_metric="logloss",
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model
