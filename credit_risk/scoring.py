"""
Scoring of one application, shared by the API and the app:
hard rules first, then the logistic regression on WOE with its explanation.
The decision is APPROVE, REVIEW (a person must check it) or REJECT.

The models are the ones trained on real data:
python pipeline.py --config config/give_me_some_credit.yaml
"""
from pathlib import Path

import joblib
import pandas as pd

from credit_risk.features.woe import transform_to_woe
from credit_risk.policy.rules import evaluate_hard_rules, manual_review_reasons
from credit_risk.policy.dti import calculate_debt_to_income

SERVING_CONFIG = "config/give_me_some_credit.yaml"
ARTIFACT_NAMES = ("preprocessor", "binning_process", "logistic_model")


def load_artifacts(models_dir) -> dict:
    paths = {name: Path(models_dir) / f"{name}.joblib" for name in ARTIFACT_NAMES}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing model files: {', '.join(missing)}. Train them with: "
            f"python pipeline.py --config {SERVING_CONFIG}"
        )
    return {name: joblib.load(path) for name, path in paths.items()}


class Scorer:
    def __init__(self, config: dict, artifacts: dict = None):
        self.config = config
        self.cutoff = config["decision"]["cutoff"]
        artifacts = artifacts or load_artifacts(config["paths"]["model_output_dir"])
        self.preprocessor = artifacts["preprocessor"]
        self.binning = artifacts["binning_process"]
        self.model = artifacts["logistic_model"]

    def score(self, application: dict) -> dict:
        """application: the applicant's data, the existing monthly debt and
        the requested loan.

        debt_to_income is NEVER taken as an input: it is always calculated
        from the income, the existing debt and the payment of the requested
        loan, so nobody can request an unpayable loan and have the model see
        it with a made-up low DTI."""
        data = dict(application)
        data["debt_to_income"] = calculate_debt_to_income(
            income_monthly=data["income_monthly"],
            loan_amount=data["loan_amount"],
            loan_term_months=data["loan_term_months"],
            other_monthly_debt=data.pop("other_monthly_debt"),
        )

        # Layer 1: hard rules, on the original values. If any is broken,
        # reject without running the model (how real underwriting works).
        reasons = evaluate_hard_rules(data, self.config)
        if reasons:
            return {"decision": "REJECT", "stage": "hard_rules", "rejection_reasons": reasons}

        # Layer 2: the model, with the same cleaning and WOE as in training.
        features = list(self.model.feature_names_in_)
        cleaned = self.preprocessor.transform(pd.DataFrame([data])[features])
        woe = transform_to_woe(self.binning, cleaned)
        probability = float(self.model.predict_proba(woe)[0, 1])

        # A logistic regression explains itself: the log-odds of default is
        # the intercept plus coefficient * WOE of each variable.
        contributions = dict(zip(features, (self.model.coef_[0] * woe.iloc[0].to_numpy()).tolist()))
        # Layer 3: manual review. It never rescues a rejection by the model:
        # it only holds back an approval.
        review_reasons = []
        if probability >= self.cutoff:
            decision = "REJECT"
        else:
            review_reasons = manual_review_reasons(data, self.config)
            decision = "REVIEW" if review_reasons else "APPROVE"

        return {
            "decision": decision,
            "stage": "model",
            "rejection_reasons": [],
            "review_reasons": review_reasons,
            "probability_of_default": probability,
            "base_value": float(self.model.intercept_[0]),
            # Largest effect first. Positive raises the risk, negative lowers it.
            "contributions": dict(
                sorted(contributions.items(), key=lambda item: abs(item[1]), reverse=True)
            ),
        }
