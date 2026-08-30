"""
Carga de datos crudos para el sistema de riesgo de credito.

Si no existe un dataset real en data/raw/, genera un dataset sintetico
con la misma estructura de columnas definida en config.yaml. Esto permite
correr el pipeline completo de punta a punta durante el desarrollo/demo.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from src.utils.financial import calculate_debt_to_income


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _generate_synthetic_data(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Genera un dataset sintetico de credito con relaciones realistas
    entre variables y probabilidad de default. Solo para desarrollo/demo,
    NO reemplaza un dataset real de produccion."""
    rng = np.random.default_rng(seed)

    age = rng.integers(21, 70, n_samples)
    income_monthly = rng.gamma(shape=5, scale=8000, size=n_samples).round(2)
    credit_utilization = rng.beta(2, 3, n_samples).round(3)
    months_employed = rng.integers(0, 300, n_samples)
    num_open_credit_lines = rng.poisson(3, n_samples)
    num_delinquencies_2y = rng.poisson(0.4, n_samples)
    loan_amount = rng.gamma(shape=3, scale=15000, size=n_samples).round(2)
    loan_term_months = rng.choice([12, 24, 36, 48, 60], n_samples)

    # DTI real: deuda existente (tarjetas, otros creditos) + cuota del
    # prestamo solicitado, todo sobre el ingreso. NO es un valor
    # independiente: depende de income_monthly, loan_amount y
    # loan_term_months, igual que se calcula en la API y en la app.
    other_monthly_debt_ratio = rng.beta(2, 8, n_samples) * 0.5
    other_monthly_debt = other_monthly_debt_ratio * income_monthly
    debt_to_income = calculate_debt_to_income(
        income_monthly, loan_amount, loan_term_months, other_monthly_debt
    ).round(3)

    employment_type = rng.choice(
        ["asalariado", "independiente", "desempleado"], n_samples, p=[0.65, 0.28, 0.07]
    )
    loan_purpose = rng.choice(
        ["consumo", "auto", "vivienda", "negocio"], n_samples, p=[0.4, 0.25, 0.2, 0.15]
    )
    home_ownership = rng.choice(["propia", "renta", "hipoteca"], n_samples, p=[0.3, 0.4, 0.3])

    # Variables protegidas: solo para auditoria de fairness, nunca como feature.
    gender = rng.choice(["M", "F"], n_samples)
    age_group = pd.cut(
        age, bins=[20, 30, 45, 60, 71], labels=["21-30", "31-45", "46-60", "61-70"]
    )

    # Score latente que determina la probabilidad de default (simulacion).
    logit = (
        -2.0
        + 3.5 * debt_to_income
        + 2.0 * credit_utilization
        + 0.6 * num_delinquencies_2y
        - 0.00002 * income_monthly
        - 0.004 * months_employed
        + np.where(employment_type == "desempleado", 1.2, 0)
    )
    prob_default = 1 / (1 + np.exp(-logit))
    default_flag = rng.binomial(1, prob_default)

    df = pd.DataFrame(
        {
            "age": age,
            "income_monthly": income_monthly,
            "debt_to_income": debt_to_income,
            "credit_utilization": credit_utilization,
            "months_employed": months_employed,
            "num_open_credit_lines": num_open_credit_lines,
            "num_delinquencies_2y": num_delinquencies_2y,
            "loan_amount": loan_amount,
            "loan_term_months": loan_term_months,
            "employment_type": employment_type,
            "loan_purpose": loan_purpose,
            "home_ownership": home_ownership,
            "gender": gender,
            "age_group": age_group.astype(str),
            "default_flag": default_flag,
        }
    )
    return df


def load_raw_data(config: dict) -> pd.DataFrame:
    """Carga el dataset crudo. Si no existe el archivo configurado,
    genera datos sinteticos y los guarda en la ruta esperada."""
    raw_path = Path(config["data"]["raw_path"])
    if raw_path.exists():
        df = pd.read_csv(raw_path)
    else:
        print(f"[load_data] No se encontro {raw_path}. Generando dataset sintetico de demo...")
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        df = _generate_synthetic_data(seed=config["project"]["seed"])
        df.to_csv(raw_path, index=False)
        print(f"[load_data] Dataset sintetico guardado en {raw_path}")
    return df


if __name__ == "__main__":
    cfg = load_config()
    data = load_raw_data(cfg)
    print(data.head())
    print(f"\nShape: {data.shape}")
    print(f"Tasa de default: {data['default_flag'].mean():.2%}")
