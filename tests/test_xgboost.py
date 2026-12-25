import copy

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from credit_risk.data.preprocess import prepare_data
from credit_risk.models.train_xgboost import train_xgboost


def test_risk_never_moves_in_the_wrong_direction(trained, config):
    model, X_test = trained.models["xgboost"]
    for column, direction in config["monotone_constraints"].items():
        values = np.linspace(X_test[column].min(), X_test[column].max(), 15)
        pd_by_value = np.array(
            [model.predict_proba(X_test.assign(**{column: v}))[:, 1] for v in values]
        )
        assert (np.diff(pd_by_value, axis=0) * direction >= -1e-6).all(), column


def test_training_stops_early(trained, config):
    model, _ = trained.models["xgboost"]
    assert model.best_iteration + 1 < config["models"]["xgboost"]["n_estimators"]


def test_limits_reduce_overfitting(trained, raw_data, config):
    """The gap between training and test AUC must be clearly smaller than with
    the original settings (300 trees of depth 4 without any limit)."""
    model, X_test = trained.models["xgboost"]
    data = prepare_data(raw_data, config)
    X_train = pd.get_dummies(data.X_train)[X_test.columns]
    unlimited = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, random_state=42,
    ).fit(X_train, data.y_train)

    def gap(m):
        train_auc = roc_auc_score(data.y_train, m.predict_proba(X_train)[:, 1])
        return train_auc - roc_auc_score(trained.y_test, m.predict_proba(X_test)[:, 1])

    assert gap(model) < gap(unlimited) - 0.05


def test_unknown_constraint_column_is_an_error(trained, config):
    _, X_test = trained.models["xgboost"]
    bad_config = copy.deepcopy(config)
    bad_config["monotone_constraints"] = {"typo": 1}
    with pytest.raises(ValueError, match="typo"):
        train_xgboost(X_test, trained.y_test, X_test, trained.y_test, bad_config)
