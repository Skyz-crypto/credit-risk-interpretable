import numpy as np
import pandas as pd
import pytest

from credit_risk.data.give_me_some_credit import COLUMN_NAMES, load_give_me_some_credit
from credit_risk.config import load_config
from credit_risk.data.load import load_raw_data
from credit_risk.data.preprocess import Preprocessor

NORMAL = {
    "SeriousDlqin2yrs": 0,
    "RevolvingUtilizationOfUnsecuredLines": 0.3,
    "age": 40,
    "NumberOfTime30-59DaysPastDueNotWorse": 0,
    "NumberOfTime60-89DaysPastDueNotWorse": 0,
    "NumberOfTimes90DaysLate": 0,
    "DebtRatio": 0.4,
    "MonthlyIncome": 5000,
    "NumberOfOpenCreditLinesAndLoans": 5,
    "NumberRealEstateLoansOrLines": 1,
    "NumberOfDependents": 0,
}


def _load(tmp_path, *changes):
    path = tmp_path / "cs-training.csv"
    pd.DataFrame([{**NORMAL, **change} for change in changes]).to_csv(path)
    return load_give_me_some_credit(path)


def test_debt_ratio_without_income_is_not_a_dti(tmp_path):
    df = _load(tmp_path, {}, {"MonthlyIncome": np.nan, "DebtRatio": 1159}, {"MonthlyIncome": 0, "DebtRatio": 900})
    assert df["debt_to_income"].iloc[0] == 0.4
    assert df[["debt_to_income", "income_monthly"]].iloc[1:].isna().all().all()


def test_impossible_values(tmp_path):
    df = _load(tmp_path, {}, {"age": 0}, {"RevolvingUtilizationOfUnsecuredLines": 50708})
    assert len(df) == 2  # age 0 is dropped
    assert np.isnan(df["credit_utilization"].iloc[1])


def test_different_borrowers_are_not_dropped_as_duplicates(tmp_path):
    no_income = {"MonthlyIncome": np.nan}
    df = _load(tmp_path, {**no_income, "DebtRatio": 100}, {**no_income, "DebtRatio": 200}, {}, {})
    assert len(df) == 3  # only the exact repetition is dropped
    assert not df.duplicated().any()


def test_age_groups(tmp_path):
    df = _load(tmp_path, *[{"age": a} for a in (18, 29, 30, 61, 62, 109)])
    assert df["age_group"].tolist() == ["18-29", "18-29", "30-44", "45-61", "62+", "62+"]


def test_missing_file_or_columns_is_an_error(tmp_path):
    config = {"data": {"source": "give_me_some_credit", "raw_path": str(tmp_path / "no.csv")}}
    with pytest.raises(FileNotFoundError, match="kaggle"):
        load_raw_data(config)
    pd.DataFrame({"age": [30]}).to_csv(tmp_path / "bad.csv")
    with pytest.raises(ValueError, match="DebtRatio"):
        load_give_me_some_credit(tmp_path / "bad.csv")


def test_config_uses_columns_that_exist_and_not_age(tmp_path):
    config = load_config("config/give_me_some_credit.yaml")
    df = _load(tmp_path, {}, {"MonthlyIncome": np.nan})
    features = config["features"]["numeric_columns"]
    assert set(features) <= set(df.columns)
    assert "age" not in features
    assert set(config["monotone_constraints"]) <= set(features)
    assert Preprocessor(config).fit(df).transform(df)[features].notna().all().all()
    assert set(COLUMN_NAMES.values()) - set(features) == {"default_flag", "age"}
