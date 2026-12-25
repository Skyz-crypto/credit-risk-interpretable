"""
Synthetic credit data, to run the whole pipeline without downloading anything.
"""
import numpy as np
import pandas as pd

from credit_risk.policy.dti import calculate_debt_to_income


def generate_synthetic_data(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generates a synthetic credit dataset with realistic relationships
    between variables and probability of default. For development/demo only,
    it does NOT replace a real production dataset."""
    rng = np.random.default_rng(seed)

    age = rng.integers(21, 70, n_samples)
    income_monthly = rng.gamma(shape=5, scale=8000, size=n_samples).round(2)
    credit_utilization = rng.beta(2, 3, n_samples).round(3)
    months_employed = rng.integers(0, 300, n_samples)
    num_open_credit_lines = rng.poisson(3, n_samples)
    num_delinquencies_2y = rng.poisson(0.4, n_samples)
    loan_amount = rng.gamma(shape=3, scale=15000, size=n_samples).round(2)
    loan_term_months = rng.choice([12, 24, 36, 48, 60], n_samples)

    # Real DTI: existing debt (cards, other loans) + payment of the requested
    # loan, all over income. It is NOT an independent value: it depends on
    # income_monthly, loan_amount and loan_term_months, the same way it is
    # calculated in the API and the app.
    other_monthly_debt_ratio = rng.beta(2, 8, n_samples) * 0.5
    other_monthly_debt = other_monthly_debt_ratio * income_monthly
    debt_to_income = calculate_debt_to_income(
        income_monthly, loan_amount, loan_term_months, other_monthly_debt
    ).round(3)

    employment_type = rng.choice(
        ["salaried", "self_employed", "unemployed"], n_samples, p=[0.65, 0.28, 0.07]
    )
    loan_purpose = rng.choice(
        ["consumer", "auto", "housing", "business"], n_samples, p=[0.4, 0.25, 0.2, 0.15]
    )
    home_ownership = rng.choice(["own", "rent", "mortgage"], n_samples, p=[0.3, 0.4, 0.3])

    # Protected variables: only for the fairness audit, never as a feature.
    gender = rng.choice(["M", "F"], n_samples)
    age_group = pd.cut(
        age, bins=[20, 30, 45, 60, 71], labels=["21-30", "31-45", "46-60", "61-70"]
    )

    # Latent score that determines the probability of default (simulation).
    logit = (
        -2.0
        + 3.5 * debt_to_income
        + 2.0 * credit_utilization
        + 0.6 * num_delinquencies_2y
        - 0.00002 * income_monthly
        - 0.004 * months_employed
        + np.where(employment_type == "unemployed", 1.2, 0)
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
