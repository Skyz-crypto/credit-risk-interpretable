import numpy as np
import pandas as pd
import pytest

from credit_risk.data.preprocess import Preprocessor, prepare_data

SMALL_CONFIG = {"features": {"numeric_columns": ["income"], "categorical_columns": ["type"]}}


def test_missing_values_are_filled_with_training_values():
    train = pd.DataFrame({"income": [1000.0, 2000.0, 3000.0], "type": ["a", "a", "b"]})
    new = pd.DataFrame({"income": [None, 2500.0], "type": [None, "b"]}).astype({"income": float})
    result = Preprocessor(SMALL_CONFIG).fit(train).transform(new)
    assert result["income"].tolist() == [2000.0, 2500.0]
    assert result["type"].tolist() == ["a", "b"]


def test_transform_does_not_change_its_input():
    train = pd.DataFrame({"income": [1000.0, 2000.0, 3000.0], "type": ["a", "a", "b"]})
    new = pd.DataFrame({"income": [9e9], "type": ["a"]})
    Preprocessor(SMALL_CONFIG).fit(train).transform(new)
    assert new["income"].iloc[0] == 9e9


def test_validation_and_test_rows_do_not_affect_training(raw_data, config):
    """Leakage check: extreme values outside the training set must not change
    anything the training set learns."""
    before = prepare_data(raw_data, config)
    tampered = raw_data.copy()
    held_out = before.X_val.index.union(before.X_test.index)
    tampered.loc[held_out, "income_monthly"] = 1e9 + np.arange(len(held_out))
    tampered.loc[held_out, "home_ownership"] = "mortgage"
    after = prepare_data(tampered, config)

    pd.testing.assert_frame_equal(before.X_train, after.X_train)
    assert before.preprocessor.fill_values_ == after.preprocessor.fill_values_
    pd.testing.assert_series_equal(before.preprocessor.upper_, after.preprocessor.upper_)
    # The held-out rows are still clipped, with the training limits.
    assert after.X_test["income_monthly"].max() == before.preprocessor.upper_["income_monthly"]


def test_duplicated_rows_do_not_cross_splits(raw_data, config):
    data = prepare_data(pd.concat([raw_data, raw_data]), config)
    table = data.to_frame()
    assert len(table) == len(raw_data)
    assert table.index.is_unique


@pytest.mark.parametrize("column", ["gender", "age_group"])
def test_protected_attributes_match_the_test_rows(raw_data, config, column):
    data = prepare_data(raw_data, config)
    expected = raw_data.loc[data.X_test.index, column]
    pd.testing.assert_series_equal(data.protected_test[column], expected)
