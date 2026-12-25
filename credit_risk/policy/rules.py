"""
Underwriting hard rules (policy cutoffs), evaluated BEFORE the ML model.
A real bank does not let a statistical model decide on applications that
already break a basic credit policy (unsustainable DTI, underage, etc.):
they are rejected right away, without running the model or spending compute
on a SHAP explanation that would not change the decision.

The thresholds live in the configuration file (hard_rules section) so policy can be
adjusted without touching code.
"""
from typing import List


def evaluate_hard_rules(client: dict, config: dict) -> List[str]:
    """Returns the list of rejection reasons from hard rules.
    An empty list means the application moves on to model evaluation."""
    rules = config["hard_rules"]
    reasons = []

    if client["debt_to_income"] > rules["max_dti"]:
        reasons.append(
            f"DTI {client['debt_to_income']:.2f} exceeds the maximum allowed "
            f"({rules['max_dti']:.2f})"
        )

    if client["age"] < rules["min_age"]:
        reasons.append(
            f"Age {client['age']} is below the minimum allowed ({rules['min_age']})"
        )

    return reasons


def manual_review_reasons(client: dict, config: dict) -> List[str]:
    """Reasons why a person must check an application before it can be
    approved. Only meaningful for applications that passed the hard rules.
    Without review_dti in the configuration there is no manual review."""
    review_dti = config["hard_rules"].get("review_dti")
    if review_dti is None or client["debt_to_income"] <= review_dti:
        return []
    return [f"DTI {client['debt_to_income']:.2f} is above {review_dti:.2f}"]
