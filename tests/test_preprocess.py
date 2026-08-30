import pandas as pd
from src.data.preprocess import clean_data


def test_clean_data_no_nulls():
    config = {
        "features": {
            "numeric_columns": ["income"],
            "categorical_columns": ["type"],
        }
    }
    df = pd.DataFrame({"income": [1000, None, 3000], "type": ["a", None, "b"]})
    result = clean_data(df, config)
    assert result.isna().sum().sum() == 0
