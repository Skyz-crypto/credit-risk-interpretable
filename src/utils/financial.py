"""
Calculos financieros compartidos: generacion de datos, API y app deben
derivar el debt-to-income de las mismas variables (ingreso, monto y plazo
del prestamo), nunca tratarlo como un valor libre o independiente.
"""

DEFAULT_ANNUAL_INTEREST_RATE = 0.22  # tasa anual tipica de credito de consumo (demo)


def monthly_loan_payment(loan_amount, loan_term_months, annual_interest_rate: float = DEFAULT_ANNUAL_INTEREST_RATE):
    """Cuota mensual estimada via amortizacion francesa."""
    monthly_rate = annual_interest_rate / 12
    return loan_amount * monthly_rate / (1 - (1 + monthly_rate) ** (-loan_term_months))


def calculate_debt_to_income(
    income_monthly,
    loan_amount,
    loan_term_months,
    other_monthly_debt=0.0,
    annual_interest_rate: float = DEFAULT_ANNUAL_INTEREST_RATE,
):
    """DTI = (deuda mensual existente + cuota del prestamo solicitado) / ingreso.

    Siempre se calcula a partir de estas variables: el DTI real de un
    solicitante depende de cuanto va a pagar por el prestamo que esta
    pidiendo
    """
    payment = monthly_loan_payment(loan_amount, loan_term_months, annual_interest_rate)
    return (other_monthly_debt + payment) / income_monthly
