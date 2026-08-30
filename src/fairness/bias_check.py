"""
Auditoria de sesgo algoritmico (fair lending).
Las variables protegidas (config['features']['protected_attributes'])
NUNCA se usan como input del modelo, solo para esta auditoria posterior
a la prediccion.
"""
import pandas as pd


def approval_rate_by_group(y_pred: pd.Series, protected_attr: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"pred": pd.Series(y_pred).reset_index(drop=True),
                        "group": pd.Series(protected_attr).reset_index(drop=True)})
    return (
        df.groupby("group")["pred"]
        .apply(lambda s: 1 - s.mean())
        .rename("tasa_aprobacion")
        .reset_index()
    )


def disparate_impact_ratio(approval_rates: pd.DataFrame, reference_group: str) -> pd.DataFrame:
    """Regla de las 4/5 partes (EEOC): un ratio < 0.8 respecto al grupo
    de referencia sugiere posible impacto adverso y debe investigarse."""
    ref_rate = approval_rates.loc[
        approval_rates["group"] == reference_group, "tasa_aprobacion"
    ].iloc[0]
    approval_rates = approval_rates.copy()
    approval_rates["disparate_impact_ratio"] = approval_rates["tasa_aprobacion"] / ref_rate
    approval_rates["alerta"] = approval_rates["disparate_impact_ratio"] < 0.8
    return approval_rates
