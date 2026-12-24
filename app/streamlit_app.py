"""
Run: streamlit run app/streamlit_app.py
Requires running `python pipeline.py` first to generate the artifacts in
models/.
"""
import sys
from pathlib import Path

# Streamlit runs this script as a standalone file, not as part of the
# package, so by default it only adds app/ to sys.path. We manually add the
# project root so `src` can be imported.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import pandas as pd
import shap
import streamlit as st
from src.data.load_data import load_config
from src.interpretability.shap_explainer import explain_single_client
from src.rules.hard_rules import evaluate_hard_rules
from src.utils.financial import calculate_debt_to_income

st.set_page_config(page_title="Interpretable Credit Risk System", layout="wide")
st.title("Credit Risk Prediction System")
st.caption("Interactive demo with real-time SHAP explainability")


@st.cache_resource
def load_artifacts(models_dir: str):
    model = joblib.load(Path(models_dir) / "xgboost_model.joblib")
    encoded_columns = joblib.load(Path(models_dir) / "encoded_columns.joblib")
    preprocessor = joblib.load(Path(models_dir) / "preprocessor.joblib")
    explainer = shap.TreeExplainer(model)
    return model, explainer, encoded_columns, preprocessor


config = load_config()
model, explainer, encoded_columns, preprocessor = load_artifacts(
    config["paths"]["model_output_dir"]
)

with st.sidebar:
    st.header("Applicant data")
    age = st.slider("Age", 18, 80, 35)
    income = st.number_input("Monthly income", 0, 200000, 15000, step=500)
    other_monthly_debt = st.number_input(
        "Existing monthly debt (cards, other loans)", 0, 200000, 0, step=100
    )
    utilization = st.slider("Credit utilization", 0.0, 1.0, 0.4)
    months_employed = st.slider("Months in current job", 0, 360, 24)
    open_lines = st.slider("Open credit lines", 0, 20, 3)
    delinquencies = st.slider("Delinquencies in 2 years", 0, 10, 0)
    loan_amount = st.number_input("Requested amount", 1000, 1000000, 50000, step=1000)
    loan_term = st.selectbox("Term (months)", [12, 24, 36, 48, 60])
    employment_type = st.selectbox(
        "Employment type", ["salaried", "self_employed", "unemployed"]
    )
    loan_purpose = st.selectbox("Purpose", ["consumer", "auto", "housing", "business"])
    home_ownership = st.selectbox("Home ownership", ["own", "rent", "mortgage"])

    # DTI is never asked for directly: it is always calculated from the
    # income, the existing debt and the payment of the requested loan.
    if income > 0:
        dti = calculate_debt_to_income(income, loan_amount, loan_term, other_monthly_debt)
        st.metric("Calculated DTI (debt / income)", f"{dti:.1%}")
    else:
        dti = None
        st.warning("Enter a monthly income greater than 0 to calculate the DTI.")

# Without income there is no DTI, so the application cannot be evaluated.
if dti is None:
    st.stop()

client_df = pd.DataFrame(
    [
        {
            "age": age,
            "income_monthly": income,
            "debt_to_income": dti,
            "credit_utilization": utilization,
            "months_employed": months_employed,
            "num_open_credit_lines": open_lines,
            "num_delinquencies_2y": delinquencies,
            "loan_amount": loan_amount,
            "loan_term_months": loan_term,
            "employment_type": employment_type,
            "loan_purpose": loan_purpose,
            "home_ownership": home_ownership,
        }
    ]
)
# Same cleaning and encoding as in training. The hard rules below use the
# original values.
client_encoded = pd.get_dummies(preprocessor.transform(client_df)).reindex(
    columns=encoded_columns, fill_value=0
)

if st.button("Evaluate application"):
    # Layer 1: hard rules. If any is broken, reject without running the
    # model (this is how real underwriting works).
    rejection_reasons = evaluate_hard_rules(client_df.iloc[0].to_dict(), config)

    if rejection_reasons:
        st.error("Application REJECTED by hard rules (does not reach the model)")
        for reason in rejection_reasons:
            st.write(f"- {reason}")
    else:
        # Layer 2: ML model + explanation, only if the hard rules passed.
        result = explain_single_client(explainer, model, client_encoded)
        prob = result["prediction"]

        col1, col2 = st.columns(2)
        col1.metric("Probability of default", f"{prob:.1%}")
        col2.metric("Suggested decision", "REJECT" if prob >= 0.5 else "APPROVE")

        st.subheader("Why this decision?")
        contrib_df = pd.DataFrame(
            result["contributions"].items(), columns=["Variable", "Contribution to score"]
        ).sort_values("Contribution to score", key=abs, ascending=False).head(10)
        st.bar_chart(contrib_df.set_index("Variable"))
        st.dataframe(contrib_df, width="stretch")
