"""
Ejecutar: streamlit run app/streamlit_app.py
Requiere haber corrido antes `python pipeline.py` para generar los
artefactos en models/.
"""
import sys
from pathlib import Path

# Streamlit ejecuta este script como archivo suelto, no como parte del
# paquete, asi que solo agrega app/ al sys.path por defecto. Agregamos
# manualmente la raiz del proyecto para poder importar `src`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import pandas as pd
import shap
import streamlit as st
from src.data.load_data import load_config
from src.interpretability.shap_explainer import explain_single_client
from src.rules.hard_rules import evaluate_hard_rules
from src.utils.financial import calculate_debt_to_income

st.set_page_config(page_title="Sistema de Riesgo de Credito Interpretable", layout="wide")
st.title("Sistema de Prediccion de Riesgo de Credito")
st.caption("Demo interactiva con explicabilidad SHAP en tiempo real")


@st.cache_resource
def load_artifacts():
    model = joblib.load("models/xgboost_model.joblib")
    encoded_columns = joblib.load("models/encoded_columns.joblib")
    explainer = shap.TreeExplainer(model)
    return model, explainer, encoded_columns


model, explainer, encoded_columns = load_artifacts()
config = load_config()

with st.sidebar:
    st.header("Datos del solicitante")
    age = st.slider("Edad", 18, 80, 35)
    income = st.number_input("Ingreso mensual", 0, 200000, 15000, step=500)
    other_monthly_debt = st.number_input(
        "Deuda mensual existente (tarjetas, otros creditos)", 0, 200000, 0, step=100
    )
    utilization = st.slider("Utilizacion de credito", 0.0, 1.0, 0.4)
    months_employed = st.slider("Meses en empleo actual", 0, 360, 24)
    open_lines = st.slider("Lineas de credito abiertas", 0, 20, 3)
    delinquencies = st.slider("Moras en 2 anios", 0, 10, 0)
    loan_amount = st.number_input("Monto solicitado", 0, 1000000, 50000, step=1000)
    loan_term = st.selectbox("Plazo (meses)", [12, 24, 36, 48, 60])
    employment_type = st.selectbox(
        "Tipo de empleo", ["asalariado", "independiente", "desempleado"]
    )
    loan_purpose = st.selectbox("Proposito", ["consumo", "auto", "vivienda", "negocio"])
    home_ownership = st.selectbox("Vivienda", ["propia", "renta", "hipoteca"])

    # El DTI nunca se pide directo: siempre se calcula a partir del
    # ingreso, la deuda existente y la cuota del prestamo solicitado.
    if income > 0:
        dti = calculate_debt_to_income(income, loan_amount, loan_term, other_monthly_debt)
        st.metric("DTI calculado (deuda / ingreso)", f"{dti:.1%}")
    else:
        dti = 0.0
        st.warning("Ingresa un ingreso mensual mayor a 0 para calcular el DTI.")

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
client_encoded = pd.get_dummies(client_df).reindex(columns=encoded_columns, fill_value=0)

if st.button("Evaluar solicitud"):
    # Capa 1: reglas duras. Si alguna se viola, se rechaza sin correr
    # el modelo (asi funciona el underwriting real).
    rejection_reasons = evaluate_hard_rules(client_df.iloc[0].to_dict(), config)

    if rejection_reasons:
        st.error("Solicitud RECHAZADA por reglas duras (no llega al modelo)")
        for reason in rejection_reasons:
            st.write(f"- {reason}")
    else:
        # Capa 2: modelo de ML + explicacion, solo si paso las reglas duras.
        result = explain_single_client(explainer, model, client_encoded)
        prob = result["prediction"]

        col1, col2 = st.columns(2)
        col1.metric("Probabilidad de default", f"{prob:.1%}")
        col2.metric("Decision sugerida", "RECHAZAR" if prob >= 0.5 else "APROBAR")

        st.subheader("¿Por que esta decision?")
        contrib_df = pd.DataFrame(
            result["contributions"].items(), columns=["Variable", "Contribucion al score"]
        ).sort_values("Contribucion al score", key=abs, ascending=False).head(10)
        st.bar_chart(contrib_df.set_index("Variable"))
        st.dataframe(contrib_df, use_container_width=True)
