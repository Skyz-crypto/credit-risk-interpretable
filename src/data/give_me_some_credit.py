"""
Loader for the Kaggle "Give Me Some Credit" dataset (cs-training.csv).

Renames the columns to the names used in the project and corrects the values
that do not mean what the column says. Missing values are only marked here:
they are filled in later with training-set values (see preprocess.py).
"""
from pathlib import Path
import pandas as pd

COLUMN_NAMES = {
    "SeriousDlqin2yrs": "default_flag",
    "RevolvingUtilizationOfUnsecuredLines": "credit_utilization",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "num_late_30_59",
    "NumberOfTime60-89DaysPastDueNotWorse": "num_late_60_89",
    "NumberOfTimes90DaysLate": "num_late_90",
    "DebtRatio": "debt_to_income",
    "MonthlyIncome": "income_monthly",
    "NumberOfOpenCreditLinesAndLoans": "num_open_credit_lines",
    "NumberRealEstateLoansOrLines": "num_real_estate_loans",
    "NumberOfDependents": "num_dependents",
}

MAX_CREDIT_UTILIZATION = 10


def load_give_me_some_credit(path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download cs-training.csv from "
            "https://www.kaggle.com/competitions/GiveMeSomeCredit"
        )
    raw = pd.read_csv(path)
    missing = set(COLUMN_NAMES) - set(raw.columns)
    if missing:
        raise ValueError(f"{path} is missing the columns: {sorted(missing)}")
    return clean_known_issues(raw[list(COLUMN_NAMES)].rename(columns=COLUMN_NAMES))


def clean_known_issues(df: pd.DataFrame) -> pd.DataFrame:
    # One borrower has age 0.
    # Repeated rows are dropped here, on the original values: the corrections
    # below blank some values and could make different borrowers look equal.
    df = df[df["age"] >= 18].drop_duplicates()
    # Not a feature: it keeps those borrowers distinct in later steps.
    df["original_debt_ratio"] = df["debt_to_income"]
    df["original_utilization"] = df["credit_utilization"]
    df["original_income"] = df["income_monthly"]

    # An income of 0 or 1 is not a real income. Without income, DebtRatio
    # holds the monthly debt in dollars instead of a ratio, so it is not a
    # valid DTI either.
    has_income = df["income_monthly"] > 1
    df["income_monthly"] = df["income_monthly"].where(has_income)
    df["debt_to_income"] = df["debt_to_income"].where(has_income)

    # Utilization is a ratio (1 = 100% of the limit). Some rows reach the
    # thousands, which look like amounts instead of ratios.
    valid = df["credit_utilization"] <= MAX_CREDIT_UTILIZATION
    df["credit_utilization"] = df["credit_utilization"].where(valid)

    # The late payment columns contain the codes 96 and 98 in 269 rows, with a
    # default rate of 55%. They are kept: the outlier clipping turns them into
    # "many late payments", which matches how those borrowers behave.

    # Only for the fairness audit, never as a feature. The last group starts
    # at 62, the age from which US lending rules (ECOA) protect applicants.
    df["age_group"] = pd.cut(
        df["age"], bins=[17, 29, 44, 61, 200], labels=["18-29", "30-44", "45-61", "62+"]
    ).astype(str)
    return df.reset_index(drop=True)
