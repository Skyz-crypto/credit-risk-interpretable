"""
Modelo baseline: Regresion Logistica sobre variables transformadas a WOE.
Estandar de la industria (scorecard tradicional tipo FICO).
"""
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression


def train_logistic_regression(
    X_train_woe: pd.DataFrame, y_train: pd.Series, config: dict
) -> LogisticRegression:
    params = config["models"]["logistic_regression"]
    model = LogisticRegression(
        l1_ratio=params["l1_ratio"],
        C=params["C"],
        max_iter=params["max_iter"],
        random_state=config["project"]["seed"],
    )
    model.fit(X_train_woe, y_train)
    return model


def coefficients_to_scorecard(
    model: LogisticRegression, feature_names: list, base_score: int = 600, pdo: int = 20
) -> pd.DataFrame:
    """Convierte los coeficientes de la regresion logistica a puntos de
    scorecard estilo FICO (Points to Double the Odds), facil de explicar
    a un jurado no tecnico."""
    factor = pdo / 0.693147  # ln(2)
    offset = base_score - factor * model.intercept_[0]

    rows = []
    for name, coef in zip(feature_names, model.coef_[0]):
        rows.append(
            {"variable": name, "coeficiente": coef, "puntos_por_unidad_woe": -coef * factor}
        )
    df = pd.DataFrame(rows).sort_values("puntos_por_unidad_woe", ascending=False)
    df.attrs["offset"] = offset
    df.attrs["factor"] = factor
    return df


def save_model(model, path: str):
    joblib.dump(model, path)
