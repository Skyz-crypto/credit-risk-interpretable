"""
Shared fixtures. The models are trained here on a small synthetic dataset, so
the tests do not depend on having run the pipeline or on the files in models/.
"""
import copy
from types import SimpleNamespace

import joblib
import pandas as pd
import pytest

from src.data.load_data import _generate_synthetic_data, load_config
from src.data.preprocess import prepare_data
from src.features.build_features import fit_woe_binning, transform_to_woe
from src.models.train_ebm import train_ebm
from src.models.train_logistic import train_logistic_regression
from src.models.train_xgboost import train_xgboost


@pytest.fixture(scope="session")
def config():
    return load_config()


@pytest.fixture(scope="session")
def raw_data():
    return _generate_synthetic_data(n_samples=2000, seed=42)


@pytest.fixture(scope="session")
def trained(config, raw_data):
    """The three trained models plus the test set each one expects."""
    data = prepare_data(raw_data, config)
    X_train, X_test, y_train, y_test = data.X_train, data.X_test, data.y_train, data.y_test

    binning = fit_woe_binning(X_train, y_train, config)
    X_train_woe = transform_to_woe(binning, X_train)
    X_val_woe = transform_to_woe(binning, data.X_val)
    X_test_woe = transform_to_woe(binning, X_test)
    X_train_enc = pd.get_dummies(X_train)
    X_val_enc = pd.get_dummies(data.X_val).reindex(columns=X_train_enc.columns, fill_value=0)
    X_test_enc = pd.get_dummies(X_test).reindex(columns=X_train_enc.columns, fill_value=0)

    return SimpleNamespace(
        binning=binning,
        preprocessor=data.preprocessor,
        X_val={"logistic": X_val_woe, "ebm": X_val_enc, "xgboost": X_val_enc},
        y_test=y_test,
        encoded_columns=list(X_train_enc.columns),
        models={
            "logistic": (train_logistic_regression(X_train_woe, y_train, config), X_test_woe),
            "ebm": (train_ebm(X_train_enc, y_train, config), X_test_enc),
            "xgboost": (train_xgboost(X_train_enc, y_train, config), X_test_enc),
        },
    )


@pytest.fixture(scope="session")
def serving_config(config, trained, tmp_path_factory):
    """Config pointing to a temporary models/ folder with the test models."""
    models_dir = tmp_path_factory.mktemp("models")
    joblib.dump(trained.models["xgboost"][0], models_dir / "xgboost_model.joblib")
    joblib.dump(trained.encoded_columns, models_dir / "encoded_columns.joblib")
    joblib.dump(trained.preprocessor, models_dir / "preprocessor.joblib")
    result = copy.deepcopy(config)
    result["paths"]["model_output_dir"] = str(models_dir)
    return result
