"""
Feature engineering con binning supervisado y WOE (Weight of Evidence),
el estandar de la industria para scorecards de credito.
"""
import pandas as pd
from optbinning import BinningProcess


def fit_woe_binning(X_train: pd.DataFrame, y_train: pd.Series, config: dict) -> BinningProcess:
    """Ajusta un binning supervisado (IV/WOE) por variable sobre el set de entrenamiento."""
    variable_names = list(X_train.columns)
    categorical_cols = [c for c in config["features"]["categorical_columns"] if c in variable_names]

    binning_process = BinningProcess(
        variable_names=variable_names,
        categorical_variables=categorical_cols,
        min_bin_size=config["woe_binning"]["min_bin_size"],
        max_n_bins=config["woe_binning"]["max_n_bins"],
    )
    binning_process.fit(X_train, y_train)
    return binning_process


def transform_to_woe(binning_process: BinningProcess, X: pd.DataFrame) -> pd.DataFrame:
    """Transforma las variables originales a su valor WOE."""
    X_woe = binning_process.transform(X, metric="woe")
    return pd.DataFrame(X_woe, columns=X.columns, index=X.index)


def get_information_value_table(binning_process: BinningProcess) -> pd.DataFrame:
    """Regresa una tabla con el IV (Information Value) de cada variable,
    util para reportar poder predictivo individual al jurado."""
    summary = binning_process.summary()
    return summary.sort_values("iv", ascending=False)


IV_INTERPRETATION = {
    (0.0, 0.02): "No predictiva",
    (0.02, 0.1): "Debil",
    (0.1, 0.3): "Media",
    (0.3, 0.5): "Fuerte",
    (0.5, float("inf")): "Sospechosa (revisar posible fuga de datos)",
}


def interpret_iv(iv_value: float) -> str:
    for (low, high), label in IV_INTERPRETATION.items():
        if low <= iv_value < high:
            return label
    return "N/A"
