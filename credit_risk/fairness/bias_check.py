"""
Algorithmic bias audit (fair lending).
Protected variables (config['features']['protected_attributes']) are NEVER
used as model input, only for this audit after the prediction.
"""
import pandas as pd


def approval_rate_by_group(y_pred: pd.Series, protected_attr: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"pred": pd.Series(y_pred).reset_index(drop=True),
                        "group": pd.Series(protected_attr).reset_index(drop=True)})
    return (
        df.groupby("group")["pred"]
        .apply(lambda s: 1 - s.mean())
        .rename("approval_rate")
        .reset_index()
    )


def disparate_impact_ratio(approval_rates: pd.DataFrame) -> pd.DataFrame:
    """Four-fifths rule (EEOC): a ratio < 0.8 relative to the group with the
    highest approval rate suggests possible adverse impact and must be
    investigated."""
    ref_rate = approval_rates["approval_rate"].max()
    approval_rates = approval_rates.copy()
    approval_rates["disparate_impact_ratio"] = approval_rates["approval_rate"] / ref_rate
    approval_rates["alert"] = approval_rates["disparate_impact_ratio"] < 0.8
    return approval_rates


def audit_protected_attributes(y_pred, protected: pd.DataFrame) -> pd.DataFrame:
    """Disparate impact for every protected attribute (one column each)."""
    tables = []
    for attribute in protected.columns:
        table = disparate_impact_ratio(approval_rate_by_group(y_pred, protected[attribute]))
        table.insert(0, "attribute", attribute)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)
