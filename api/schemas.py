from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ClientRequest(BaseModel):
    # Without this, JSON "Infinity" would pass the gt/ge checks (an infinite
    # income gives a DTI of 0).
    model_config = ConfigDict(allow_inf_nan=False)

    age: int = Field(..., ge=18, le=100)
    income_monthly: float = Field(..., gt=0)
    other_monthly_debt: float = Field(0.0, ge=0)
    credit_utilization: float = Field(..., ge=0, le=1)
    months_employed: int = Field(..., ge=0)
    num_open_credit_lines: int = Field(..., ge=0)
    num_delinquencies_2y: int = Field(..., ge=0)
    loan_amount: float = Field(..., gt=0)
    # Range of terms the models were trained on.
    loan_term_months: int = Field(..., ge=12, le=60)
    # Only categories seen in training: an unknown one would be encoded as
    # all zeros and scored silently.
    employment_type: Literal["salaried", "self_employed", "unemployed"]
    loan_purpose: Literal["consumer", "auto", "housing", "business"]
    home_ownership: Literal["own", "rent", "mortgage"]


class ScoreResponse(BaseModel):
    decision: str
    stage: str  # "hard_rules" | "model"
    rejection_reasons: list[str] = []
    probability_of_default: Optional[float] = None
    base_value: Optional[float] = None
    top_contributions: Optional[dict] = None
