from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from credit_risk.data.give_me_some_credit import MAX_CREDIT_UTILIZATION


class ClientRequest(BaseModel):
    # allow_inf_nan: without it, JSON "Infinity" would pass the gt/ge checks
    # (an infinite income gives a DTI of 0).
    # extra="forbid": a misspelled or outdated field is an error instead of
    # being ignored silently.
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    age: int = Field(..., ge=18, le=100)  # only for the hard rule, not a model input
    income_monthly: float = Field(..., gt=0)
    # Existing monthly debt payments: mortgage, loans, cards, alimony.
    other_monthly_debt: float = Field(..., ge=0)
    # Balance / limit of cards and credit lines: 1 = 100% of the limit.
    credit_utilization: float = Field(..., ge=0, le=MAX_CREDIT_UTILIZATION)
    # Times this many days late in the last 2 years.
    num_late_30_59: int = Field(..., ge=0)
    num_late_60_89: int = Field(..., ge=0)
    num_late_90: int = Field(..., ge=0)
    num_open_credit_lines: int = Field(..., ge=0)
    num_real_estate_loans: int = Field(..., ge=0)
    num_dependents: int = Field(..., ge=0)
    # Requested loan: used for the DTI.
    loan_amount: float = Field(..., gt=0)
    loan_term_months: int = Field(..., ge=12, le=60)


class ScoreResponse(BaseModel):
    decision: str  # "APPROVE" | "REVIEW" | "REJECT"
    stage: str  # "hard_rules" | "model"
    rejection_reasons: list[str] = []
    review_reasons: list[str] = []
    probability_of_default: Optional[float] = None
    base_value: Optional[float] = None
    top_contributions: Optional[dict] = None
