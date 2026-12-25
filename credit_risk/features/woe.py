"""
Feature engineering with supervised binning and WOE (Weight of Evidence),
the industry standard for credit scorecards.
"""
import pandas as pd
from optbinning import BinningProcess


def fit_woe_binning(X_train: pd.DataFrame, y_train: pd.Series, config: dict) -> BinningProcess:
    """Fits a supervised binning (IV/WOE) per variable on the training set."""
    variable_names = list(X_train.columns)
    categorical_cols = [c for c in config["features"]["categorical_columns"] if c in variable_names]

    # Risk direction: the event rate of those bins can only go one way.
    directions = config.get("monotone_constraints", {})
    fit_params = {
        col: {"monotonic_trend": "ascending" if direction == 1 else "descending"}
        for col, direction in directions.items()
        if col in variable_names
    }

    binning_process = BinningProcess(
        variable_names=variable_names,
        categorical_variables=categorical_cols,
        min_bin_size=config["woe_binning"]["min_bin_size"],
        max_n_bins=config["woe_binning"]["max_n_bins"],
        binning_fit_params=fit_params,
    )
    binning_process.fit(X_train, y_train)
    return binning_process


def transform_to_woe(binning_process: BinningProcess, X: pd.DataFrame) -> pd.DataFrame:
    """Transforms the original variables into their WOE value."""
    X_woe = binning_process.transform(X, metric="woe")
    return pd.DataFrame(X_woe, columns=X.columns, index=X.index)


def get_information_value_table(binning_process: BinningProcess) -> pd.DataFrame:
    """Returns a table with the IV (Information Value) of each variable,
    useful to report individual predictive power to the judges."""
    summary = binning_process.summary()[["name", "iv"]].copy()
    summary["interpretation"] = summary["iv"].map(interpret_iv)
    return summary.sort_values("iv", ascending=False).reset_index(drop=True)


IV_INTERPRETATION = {
    (0.0, 0.02): "Not predictive",
    (0.02, 0.1): "Weak",
    (0.1, 0.3): "Medium",
    (0.3, 0.5): "Strong",
    (0.5, float("inf")): "Suspicious (check for possible data leakage)",
}


def interpret_iv(iv_value: float) -> str:
    for (low, high), label in IV_INTERPRETATION.items():
        if low <= iv_value < high:
            return label
    return "N/A"
