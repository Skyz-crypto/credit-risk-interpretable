"""
Limpieza de datos y split train/val/test estratificado.
"""
from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split


def clean_data(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    df = df.copy()

    numeric_cols = config["features"]["numeric_columns"]
    categorical_cols = config["features"]["categorical_columns"]

    # Imputacion simple: mediana para numericas, moda para categoricas.
    # En produccion esto debe documentarse y justificarse en el model card.
    for col in numeric_cols:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    for col in categorical_cols:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode().iloc[0])

    df = df.drop_duplicates()

    # Clipping de outliers extremos (percentil 0.5 - 99.5) en numericas.
    for col in numeric_cols:
        if col in df.columns:
            low, high = df[col].quantile([0.005, 0.995])
            df[col] = df[col].clip(lower=low, upper=high)

    return df.reset_index(drop=True)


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
