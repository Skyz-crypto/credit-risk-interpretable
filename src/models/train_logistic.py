"""
Baseline model: Logistic Regression on WOE-transformed variables.
Industry standard (traditional FICO-style scorecard).
"""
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

    # A higher WOE means lower risk, so coefficients must be negative. A
    # positive one would turn that variable's risk direction upside down.
    directions = config.get("monotone_constraints", {})
    wrong = [
        col for col, coef in zip(X_train_woe.columns, model.coef_[0])
        if col in directions and coef > 0
    ]
    if wrong:
        raise ValueError(f"Logistic regression reverses the risk direction of: {wrong}")
    return model


def coefficients_to_scorecard(
    model: LogisticRegression, feature_names: list, base_score: int = 600, pdo: int = 20
) -> pd.DataFrame:
    """Converts the logistic regression coefficients into FICO-style
    scorecard points (Points to Double the Odds), easy to explain to a
    non-technical audience.

    Client score = base_points + sum(points_per_woe_unit * WOE)."""
    factor = pdo / 0.693147  # ln(2)
    offset = base_score - factor * model.intercept_[0]

    rows = []
    for name, coef in zip(feature_names, model.coef_[0]):
        rows.append(
            {
                "variable": name,
                "coefficient": coef,
                "points_per_woe_unit": -coef * factor,
                "base_points": offset,
            }
        )
    return pd.DataFrame(rows).sort_values("points_per_woe_unit", ascending=False)
