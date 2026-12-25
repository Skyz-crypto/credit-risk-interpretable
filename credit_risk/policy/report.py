"""
What the whole credit policy does to the test borrowers: hard rules, model
cutoff and manual review together, as the API applies them. The model-only
reports overstate the approval rate, because they leave the rules out.
"""
from typing import Callable, Tuple

import numpy as np
import pandas as pd

from credit_risk.fairness.bias_check import audit_protected_attributes
from credit_risk.policy.rules import evaluate_hard_rules, manual_review_reasons
from credit_risk.policy.dti import monthly_loan_payment


def rule_masks(clients: pd.DataFrame, config: dict) -> Tuple[np.ndarray, np.ndarray]:
    """For each client (age, debt_to_income): is it rejected by the hard rules,
    and would an approval need manual review."""
    records = clients[["age", "debt_to_income"]].to_dict("records")
    rejected = np.array([bool(evaluate_hard_rules(c, config)) for c in records])
    review = np.array([bool(manual_review_reasons(c, config)) for c in records])
    return rejected, review


def decide(probability, cutoff: float, rejected_by_rules, needs_review) -> np.ndarray:
    """Same order as Scorer: hard rules, then the model, then manual review."""
    return np.select(
        [rejected_by_rules, probability >= cutoff, needs_review],
        ["REJECT_RULES", "REJECT_MODEL", "REVIEW"],
        default="APPROVE",
    )


def build_policy_report(
    raw_test: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test,
    protected_test: pd.DataFrame,
    preprocessor,
    predict_pd: Callable[[pd.DataFrame], np.ndarray],
    config: dict,
    cutoffs,
) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
    """Returns the outcomes per loan scenario and cutoff, the fairness audit at
    the configured cutoff, and how many borrowers were left out because they
    have no DTI (no reported income).

    With policy_report in the configuration, debt_to_income in the data is the
    existing debt only, and the payment of each example loan is added to it.
    Without it, the DTI of the data already includes the loan."""
    scenarios = config.get("policy_report")
    loans = scenarios["loan_amounts"] if scenarios else [None]

    known = raw_test["debt_to_income"].notna().to_numpy()
    raw = raw_test[known]
    X = X_test[known]
    y = np.asarray(y_test)[known]
    protected = protected_test[known]

    outcomes, audits = [], []
    for loan in loans:
        dti = raw["debt_to_income"]
        features = X
        label = "included in the data"
        if loan is not None:
            payment = monthly_loan_payment(loan, scenarios["loan_term_months"])
            dti = dti + payment / raw["income_monthly"]
            # The model sees the DTI with the new loan, as in the API.
            features = preprocessor.transform(X.assign(debt_to_income=dti))
            label = str(loan)

        probability = predict_pd(features)
        rejected, review = rule_masks(pd.DataFrame({"age": raw["age"], "debt_to_income": dti}), config)

        for cutoff in sorted({*cutoffs, config["decision"]["cutoff"]}):
            decision = decide(probability, cutoff, rejected, review)
            approved, in_review = decision == "APPROVE", decision == "REVIEW"
            outcomes.append(
                {
                    "loan_amount": label,
                    "cutoff": cutoff,
                    "applicants": len(y),
                    "approved": approved.mean(),
                    "review": in_review.mean(),
                    "rejected_by_rules": (decision == "REJECT_RULES").mean(),
                    "rejected_by_model": (decision == "REJECT_MODEL").mean(),
                    "default_rate_approved": y[approved].mean() if approved.any() else np.nan,
                    "default_rate_review": y[in_review].mean() if in_review.any() else np.nan,
                }
            )

        # Fairness depends on what the reviewers decide, so show both ends.
        decision = decide(probability, config["decision"]["cutoff"], rejected, review)
        for view, accepted in (
            ("automatic approvals", decision == "APPROVE"),
            ("all reviews approved", np.isin(decision, ["APPROVE", "REVIEW"])),
        ):
            audit = audit_protected_attributes((~accepted).astype(int), protected)
            audit.insert(0, "approvals_counted", view)
            audit.insert(0, "loan_amount", label)
            audits.append(audit)

    return pd.DataFrame(outcomes), pd.concat(audits, ignore_index=True), int((~known).sum())
