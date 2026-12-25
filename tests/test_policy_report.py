import numpy as np
import pandas as pd
import pytest

from credit_risk.data.load import load_raw_data
from credit_risk.data.preprocess import Preprocessor, prepare_data
from credit_risk.policy.report import build_policy_report
from credit_risk.scoring import Scorer

CONFIG = {
    "features": {"numeric_columns": ["debt_to_income", "risk"], "categorical_columns": []},
    "hard_rules": {"review_dti": 0.5, "max_dti": 0.8, "min_age": 18},
    "decision": {"cutoff": 0.14},
    "policy_report": {"loan_amounts": [0, 10000], "loan_term_months": 36},
}


def _report(config=CONFIG):
    # Five borrowers: fine, review, over the DTI limit, risky, and no income.
    raw = pd.DataFrame(
        {
            "age": [30, 30, 50, 50, 50],
            "income_monthly": [5000.0, 5000.0, 5000.0, 5000.0, np.nan],
            "debt_to_income": [0.10, 0.60, 0.90, 0.10, np.nan],
            "risk": [0.05, 0.05, 0.05, 0.30, 0.05],
        }
    )
    preprocessor = Preprocessor(config).fit(raw)
    preprocessor.lower_[:], preprocessor.upper_[:] = 0, 10
    return build_policy_report(
        raw,
        preprocessor.transform(raw[["debt_to_income", "risk"]]),
        [0, 1, 1, 1, 0],
        pd.DataFrame({"age_group": ["a", "a", "b", "b", "b"]}),
        preprocessor,
        lambda X: X["risk"].to_numpy(),  # stand-in model: PD = the risk column
        config,
        [0.5],
    )


def _row(outcomes, loan, cutoff=0.14):
    return outcomes[(outcomes["loan_amount"] == loan) & (outcomes["cutoff"] == cutoff)].iloc[0]


def test_outcomes_follow_the_policy():
    outcomes, _, without_dti = _report()
    assert without_dti == 1  # no income, no DTI
    row = _row(outcomes, "0")
    assert row["applicants"] == 4
    assert [row[c] for c in ("approved", "review", "rejected_by_rules", "rejected_by_model")] == [0.25] * 4
    assert row["default_rate_approved"] == 0
    assert row["default_rate_review"] == 1
    # A looser cutoff approves the risky one.
    assert _row(outcomes, "0", 0.5)["approved"] == 0.5


def test_the_new_loan_payment_counts_in_the_dti():
    # 60,000 over 36 months is about 2,291 a month, 46 points of a 5,000 income:
    # the borrower at 10% moves to review and the one at 60% passes the limit.
    heavy = {**CONFIG, "policy_report": {"loan_amounts": [60000], "loan_term_months": 36}}
    row = _row(_report(heavy)[0], "60000")
    assert row["approved"] == 0
    assert row["review"] == 0.25
    assert row["rejected_by_rules"] == 0.5


def test_fairness_counts_reviews_both_ways():
    _, audit, _ = _report()
    ratios = audit[audit["loan_amount"] == "0"].set_index(["approvals_counted", "group"])
    assert ratios.loc[("automatic approvals", "b"), "disparate_impact_ratio"] == 0
    assert ratios.loc[("all reviews approved", "a"), "approval_rate"] == 1


@pytest.mark.parametrize("loan", [0, 10000])
def test_report_decides_like_the_api(serving_config, loan):
    """One borrower at a time through the report and through the Scorer."""
    config = {**serving_config, "policy_report": {"loan_amounts": [loan], "loan_term_months": 36}}
    data = prepare_data(load_raw_data(config), config)
    scorer = Scorer(config)
    sample = data.raw_test.head(40)

    for index, borrower in sample.iterrows():
        one = data.raw_test.loc[[index]]
        outcomes, _, _ = build_policy_report(
            one,
            data.X_test.loc[[index]],
            data.y_test.loc[[index]],
            data.protected_test.loc[[index]],
            scorer.preprocessor,
            lambda X: scorer.model.predict_proba(scorer.binning.transform(X, metric="woe"))[:, 1],
            config,
            [],
        )
        # The Scorer needs a loan above 0: one cent stands for "no new loan".
        expected = scorer.score(
            {
                **{name: borrower[name] for name in config["features"]["numeric_columns"]},
                "age": borrower["age"],
                "other_monthly_debt": borrower["debt_to_income"] * borrower["income_monthly"],
                "loan_amount": loan or 0.01,
                "loan_term_months": 36,
            }
        )["decision"]
        row = outcomes.iloc[0]
        actual = (
            "APPROVE" if row["approved"] else "REVIEW" if row["review"] else "REJECT"
        )
        assert actual == expected, index
