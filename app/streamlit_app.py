"""
Run: streamlit run app/streamlit_app.py
Requires training the models on real data first:
python pipeline.py --config config/give_me_some_credit.yaml
"""
import sys
from pathlib import Path

# Streamlit runs this script as a standalone file, not as part of the
# package, so by default it only adds app/ to sys.path. We manually add the
# project root so `credit_risk` can be imported.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st
from credit_risk.data.give_me_some_credit import MAX_CREDIT_UTILIZATION
from credit_risk.config import load_config
from credit_risk.scoring import SERVING_CONFIG, Scorer, load_artifacts
from credit_risk.policy.dti import calculate_debt_to_income

st.set_page_config(page_title="Interpretable Credit Risk System", layout="wide")
st.title("Credit Risk Prediction System")
st.caption("Logistic regression scorecard: every decision is explained variable by variable")


@st.cache_resource
def cached_artifacts(models_dir: str):
    return load_artifacts(models_dir)


config = load_config(SERVING_CONFIG)
try:
    scorer = Scorer(config, cached_artifacts(config["paths"]["model_output_dir"]))
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

with st.sidebar:
    st.header("Applicant data")
    age = st.slider("Age", 18, 100, 35)
    income = st.number_input("Monthly income", 0, 1000000, 5000, step=500)
    other_monthly_debt = st.number_input(
        "Existing monthly debt (mortgage, loans, cards)", 0, 1000000, 1000, step=100
    )
    utilization = st.slider(
        "Credit utilization (1 = 100% of the limit)", 0.0, float(MAX_CREDIT_UTILIZATION / 5), 0.3
    )
    late_30 = st.number_input("Times 30-59 days late (2 years)", 0, 98, 0)
    late_60 = st.number_input("Times 60-89 days late (2 years)", 0, 98, 0)
    late_90 = st.number_input("Times 90+ days late (2 years)", 0, 98, 0)
    open_lines = st.number_input("Open credit lines and loans", 0, 100, 5)
    real_estate = st.number_input("Mortgage and real estate loans", 0, 50, 1)
    dependents = st.number_input("Dependents", 0, 20, 0)

    st.header("Requested loan")
    loan_amount = st.number_input("Requested amount", 500, 1000000, 10000, step=500)
    loan_term = st.selectbox("Term (months)", [12, 24, 36, 48, 60], index=2)

    # DTI is never asked for directly: it is always calculated from the
    # income, the existing debt and the payment of the requested loan.
    if income > 0:
        dti = calculate_debt_to_income(income, loan_amount, loan_term, other_monthly_debt)
        st.metric("DTI including the new loan", f"{dti:.1%}")
    else:
        st.warning("Enter a monthly income greater than 0 to calculate the DTI.")

# Without income there is no DTI, so the application cannot be evaluated.
if income <= 0:
    st.stop()

if st.button("Evaluate application"):
    result = scorer.score(
        {
            "age": age,
            "income_monthly": income,
            "other_monthly_debt": other_monthly_debt,
            "credit_utilization": utilization,
            "num_late_30_59": late_30,
            "num_late_60_89": late_60,
            "num_late_90": late_90,
            "num_open_credit_lines": open_lines,
            "num_real_estate_loans": real_estate,
            "num_dependents": dependents,
            "loan_amount": loan_amount,
            "loan_term_months": loan_term,
        }
    )

    if result["stage"] == "hard_rules":
        st.error("Application REJECTED by hard rules (does not reach the model)")
        for reason in result["rejection_reasons"]:
            st.write(f"- {reason}")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("Probability of default", f"{result['probability_of_default']:.1%}")
        col2.metric("Rejected from", f"{scorer.cutoff:.0%}")
        col3.metric("Suggested decision", result["decision"])
        if result["review_reasons"]:
            st.warning(
                "Manual review required: the model accepts the risk, but "
                + "; ".join(result["review_reasons"])
            )

        st.subheader("Why this decision?")
        st.caption("Positive values raise the risk, negative values lower it (log-odds).")
        contrib_df = pd.DataFrame(
            result["contributions"].items(), columns=["Variable", "Contribution to risk"]
        )
        st.bar_chart(contrib_df.set_index("Variable"))
        st.dataframe(contrib_df, width="stretch")
