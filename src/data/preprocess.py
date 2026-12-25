"""
Stratified train/val/test split and data cleaning.

Order matters: the split comes first and everything the cleaning learns
(medians, modes, outlier limits) comes from the training set only. Learning it
from the full dataset would leak validation/test information into training.
"""
from dataclasses import dataclass
from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split


class Preprocessor:
    """Imputation and outlier clipping. It is fitted on the training set and
    saved with the models, so the API and the app clean each application
    exactly as in training."""

    def __init__(self, config: dict):
        self.numeric_columns = list(config["features"]["numeric_columns"])
        self.categorical_columns = list(config["features"]["categorical_columns"])

    def fit(self, X_train: pd.DataFrame) -> "Preprocessor":
        # Simple imputation: median for numeric, mode for categorical.
        # In production this must be documented and justified in the model card.
        medians = X_train[self.numeric_columns].median()
        modes = {col: X_train[col].mode().iloc[0] for col in self.categorical_columns}
        self.fill_values_ = {**medians.to_dict(), **modes}

        # Limits for extreme outliers (percentile 0.5 - 99.5).
        numeric = X_train[self.numeric_columns].fillna(self.fill_values_)
        self.lower_ = numeric.quantile(0.005)
        self.upper_ = numeric.quantile(0.995)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.fillna(self.fill_values_)
        for col in self.numeric_columns:
            X[col] = X[col].clip(lower=self.lower_[col], upper=self.upper_[col])
        return X


@dataclass
class PreparedData:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    protected_test: pd.DataFrame  # only for the fairness audit
    preprocessor: Preprocessor
    raw_test: pd.DataFrame  # original values, for the policy report

    def to_frame(self) -> pd.DataFrame:
        """All the clean data in one table, with a column for the split."""
        parts = [
            X.assign(**{y.name: y, "split": name})
            for name, X, y in (
                ("train", self.X_train, self.y_train),
                ("val", self.X_val, self.y_val),
                ("test", self.X_test, self.y_test),
            )
        ]
        return pd.concat(parts)


def prepare_data(df: pd.DataFrame, config: dict) -> PreparedData:
    """Raw data -> clean splits, without leaking val/test into training."""
    # Duplicates are dropped before the split so that the same row cannot end
    # up both in training and in test.
    df = df.drop_duplicates().reset_index(drop=True)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df, config)
    preprocessor = Preprocessor(config).fit(X_train)

    return PreparedData(
        X_train=preprocessor.transform(X_train),
        X_val=preprocessor.transform(X_val),
        X_test=preprocessor.transform(X_test),
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        protected_test=df.loc[X_test.index, config["features"]["protected_attributes"]],
        preprocessor=preprocessor,
        raw_test=df.loc[X_test.index],
    )


def split_data(
    df: pd.DataFrame, config: dict
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    target = config["data"]["target_column"]
    test_size = config["data"]["test_size"]
    val_size = config["data"]["val_size"]
    seed = config["project"]["seed"]

    feature_cols = (
        config["features"]["numeric_columns"] + config["features"]["categorical_columns"]
    )

    X = df[feature_cols]
    y = df[target]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=(test_size + val_size), stratify=y, random_state=seed
    )
    relative_val = val_size / (test_size + val_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=(1 - relative_val), stratify=y_temp, random_state=seed
    )

    return X_train, X_val, X_test, y_train, y_val, y_test
