import numpy as np
from credit_risk.models.metrics import ks_statistic, gini_coefficient, full_metrics_report


def test_gini_perfect_separation():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert gini_coefficient(y_true, y_prob) > 0.9


def test_ks_range():
    y_true = np.array([0, 1, 0, 1, 0, 1])
    y_prob = np.array([0.2, 0.8, 0.3, 0.7, 0.1, 0.9])
    ks = ks_statistic(y_true, y_prob)
    assert 0 <= ks <= 1


def test_full_metrics_report_keys():
    y_true = np.array([0, 1, 0, 1])
    y_prob = np.array([0.1, 0.9, 0.2, 0.8])
    report = full_metrics_report(y_true, y_prob)
    assert "auc" in report and "ks" in report and "gini" in report
