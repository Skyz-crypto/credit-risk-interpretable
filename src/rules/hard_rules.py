"""
Underwriting hard rules (policy cutoffs), evaluated BEFORE the ML model.
A real bank does not let a statistical model decide on applications that
already break a basic credit policy (unsustainable DTI, underage, etc.):
they are rejected right away, without running the model or spending compute
on a SHAP explanation that would not change the decision.

The thresholds live in config.yaml (hard_rules section) so policy can be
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
