"""
Shared fixtures. The models are trained here on small made-up datasets, so
the tests do not depend on having run the pipeline, on the files in models/ or
on the Kaggle file.
"""
import copy
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest

from credit_risk.config import load_config
from credit_risk.data.load import load_raw_data
from credit_risk.data.synthetic import generate_synthetic_data
from credit_risk.data.preprocess import prepare_data
from credit_risk.features.woe import fit_woe_binning, transform_to_woe
from credit_risk.models.train_ebm import train_ebm
from credit_risk.models.train_logistic import train_logistic_regression
from credit_risk.models.train_xgboost import train_xgboost
from credit_risk.scoring import SERVING_CONFIG


@pytest.fixture(scope="session")
def config():
    return load_config()


@pytest.fixture(scope="session")
def raw_data():
    return generate_synthetic_data(n_samples=2000, seed=42)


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
            "xgboost": (train_xgboost(X_train_enc, y_train, X_val_enc, data.y_val, config), X_test_enc),
        },
    )


def _fake_give_me_some_credit(n=6000, seed=0):
    """Made-up data with the columns of the Kaggle file."""
    rng = np.random.default_rng(seed)
    util = rng.beta(1.2, 3, n) * 1.2
    late_30, late_60, late_90 = (rng.poisson(rate, n) for rate in (0.3, 0.1, 0.1))
    debt_ratio = rng.gamma(2, 0.15, n)
    income = (rng.gamma(4, 1500, n) + 500).round()
    logit = (
        -3.5 + 2.5 * util + 0.7 * late_30 + 1.0 * late_60 + 1.1 * late_90
        + 1.5 * debt_ratio - 0.00015 * income
    )
    return pd.DataFrame(
        {
            "SeriousDlqin2yrs": rng.binomial(1, 1 / (1 + np.exp(-logit))),
            "RevolvingUtilizationOfUnsecuredLines": util,
            "age": rng.integers(21, 80, n),
            "NumberOfTime30-59DaysPastDueNotWorse": late_30,
            "NumberOfTime60-89DaysPastDueNotWorse": late_60,
            "NumberOfTimes90DaysLate": late_90,
            "DebtRatio": debt_ratio,
            "MonthlyIncome": income,
            "NumberOfOpenCreditLinesAndLoans": rng.poisson(8, n),
            "NumberRealEstateLoansOrLines": rng.poisson(1, n),
            "NumberOfDependents": rng.poisson(0.7, n),
        }
    )


@pytest.fixture(scope="session")
def serving_config(tmp_path_factory):
    """The configuration of the API and the app, pointing to models trained
    here and saved in a temporary folder."""
    folder = tmp_path_factory.mktemp("serving")
    config = load_config(SERVING_CONFIG)
    config["data"]["raw_path"] = str(folder / "cs-training.csv")
    config["paths"]["model_output_dir"] = str(folder)
    _fake_give_me_some_credit().to_csv(config["data"]["raw_path"])

    data = prepare_data(load_raw_data(config), config)
    binning = fit_woe_binning(data.X_train, data.y_train, config)
    model = train_logistic_regression(
        transform_to_woe(binning, data.X_train), data.y_train, config
    )
    joblib.dump(data.preprocessor, folder / "preprocessor.joblib")
    joblib.dump(binning, folder / "binning_process.joblib")
    joblib.dump(model, folder / "logistic_model.joblib")
    return config


@pytest.fixture
def application():
    return {
        "age": 35,
        "income_monthly": 6000,
        "other_monthly_debt": 500,
        "credit_utilization": 0.2,
        "num_late_30_59": 0,
        "num_late_60_89": 0,
        "num_late_90": 0,
        "num_open_credit_lines": 5,
        "num_real_estate_loans": 1,
        "num_dependents": 0,
        "loan_amount": 10000,
        "loan_term_months": 36,
    }
