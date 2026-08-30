from typing import Optional

from pydantic import BaseModel, Field


class ClientRequest(BaseModel):
    age: int = Field(..., ge=18, le=100)
    income_monthly: float = Field(..., gt=0)
    other_monthly_debt: float = Field(0.0, ge=0)
    credit_utilization: float = Field(..., ge=0, le=1)
    months_employed: int = Field(..., ge=0)
    num_open_credit_lines: int = Field(..., ge=0)
    num_delinquencies_2y: int = Field(..., ge=0)
    loan_amount: float = Field(..., gt=0)
    loan_term_months: int
    employment_type: str
    loan_purpose: str
    home_ownership: str


class ScoreResponse(BaseModel):
    decision: str
    stage: str  # "reglas_duras" | "modelo"
    rejection_reasons: list[str] = []
    probability_of_default: Optional[float] = None
    base_value: Optional[float] = None
    top_contributions: Optional[dict] = None
