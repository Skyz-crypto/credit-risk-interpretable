"""
Metricas estandar de la industria de riesgo crediticio.
"""
import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Kolmogorov-Smirnov statistic: separacion maxima entre las
    distribuciones acumuladas de buenos y malos pagadores."""
    good = y_prob[y_true == 0]
    bad = y_prob[y_true == 1]
    return float(ks_2samp(good, bad).statistic)


def gini_coefficient(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Gini = 2*AUC - 1, metrica estandar en scorecards."""
    auc = roc_auc_score(y_true, y_prob)
    return float(2 * auc - 1)


def population_stability_index(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """PSI: mide si la distribucion del score se ha 'movido' respecto
    al set de entrenamiento (drift). PSI < 0.1 estable, 0.1-0.25 revisar,
    > 0.25 cambio significativo -> re-entrenar."""
    breakpoints = np.quantile(expected, np.linspace(0, 1, bins + 1))
    breakpoints[0], breakpoints[-1] = -np.inf, np.inf

    expected_pct = np.histogram(expected, breakpoints)[0] / len(expected)
    actual_pct = np.histogram(actual, breakpoints)[0] / len(actual)

    expected_pct = np.clip(expected_pct, 1e-6, None)
    actual_pct = np.clip(actual_pct, 1e-6, None)

    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi)


def full_metrics_report(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return {
        "auc": roc_auc_score(y_true, y_prob),
        "gini": gini_coefficient(y_true, y_prob),
        "ks": ks_statistic(y_true, y_prob),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }
