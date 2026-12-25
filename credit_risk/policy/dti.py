"""
Shared financial calculations: data generation, API and app must derive the
debt-to-income from the same variables (income, loan amount and term), never
treat it as a free or independent value.
"""
import numpy as np

DEFAULT_ANNUAL_INTEREST_RATE = 0.22  # typical annual rate for consumer credit (demo)


def monthly_loan_payment(loan_amount, loan_term_months, annual_interest_rate: float = DEFAULT_ANNUAL_INTEREST_RATE):
    """Estimated monthly payment using French amortization."""
    if np.any(np.asarray(loan_term_months) <= 0):
        raise ValueError("loan_term_months must be greater than 0")
    monthly_rate = annual_interest_rate / 12
    return loan_amount * monthly_rate / (1 - (1 + monthly_rate) ** (-loan_term_months))


def calculate_debt_to_income(
    income_monthly,
    loan_amount,
    loan_term_months,
    other_monthly_debt=0.0,
    annual_interest_rate: float = DEFAULT_ANNUAL_INTEREST_RATE,
):
    """DTI = (existing monthly debt + payment of the requested loan) / income.

    It is always calculated from these variables: an applicant's real DTI
    depends on how much they will pay for the loan they are requesting.
    """
    if np.any(np.asarray(income_monthly) <= 0):
        raise ValueError("income_monthly must be greater than 0")
    payment = monthly_loan_payment(loan_amount, loan_term_months, annual_interest_rate)
    return (other_monthly_debt + payment) / income_monthly
