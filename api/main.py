"""
API de scoring con explicacion incluida (FastAPI).
Ejecutar: uvicorn api.main:app --reload
Requiere haber corrido antes `python pipeline.py` para generar los
artefactos en models/.
"""
import joblib
import pandas as pd
import shap
from fastapi import FastAPI

from api.schemas import ClientRequest, ScoreResponse
from src.data.load_data import load_config
from src.interpretability.shap_explainer import explain_single_client
from src.rules.hard_rules import evaluate_hard_rules
from src.utils.financial import calculate_debt_to_income

app = FastAPI(title="Credit Risk Scoring API", version="1.0")

MODEL_PATH = "models/xgboost_model.joblib"
ENCODED_COLUMNS_PATH = "models/encoded_columns.joblib"
DECISION_THRESHOLD = 0.5

model = None
explainer = None
encoded_columns = None
config = None


@app.on_event("startup")
def load_artifacts():
    global model, explainer, encoded_columns, config
    model = joblib.load(MODEL_PATH)
    encoded_columns = joblib.load(ENCODED_COLUMNS_PATH)
    explainer = shap.TreeExplainer(model)
    config = load_config()


def _encode_client(client_df: pd.DataFrame) -> pd.DataFrame:
    """Aplica el mismo one-hot encoding usado en entrenamiento y alinea
    las columnas (mismo orden, columnas faltantes = 0)."""
    encoded = pd.get_dummies(client_df)
    encoded = encoded.reindex(columns=encoded_columns, fill_value=0)
    return encoded


def _build_client_frame(client: ClientRequest) -> pd.DataFrame:
    """Construye el DataFrame de entrada al modelo. El debt_to_income
    NUNCA se toma directo del request: siempre se calcula a partir del
    ingreso, el monto y el plazo del prestamo solicitado (mas deuda
    existente), para que sea imposible pedir un prestamo impagable y
    que el modelo lo vea con un DTI bajo inventado."""
    data = client.dict()
    other_monthly_debt = data.pop("other_monthly_debt")
    data["debt_to_income"] = calculate_debt_to_income(
        income_monthly=data["income_monthly"],
        loan_amount=data["loan_amount"],
        loan_term_months=data["loan_term_months"],
        other_monthly_debt=other_monthly_debt,
    )
    return pd.DataFrame([data])


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score", response_model=ScoreResponse)
def score_client(client: ClientRequest):
    client_df = _build_client_frame(client)

    # Capa 1: reglas duras. Si alguna se viola, se rechaza sin correr
    # el modelo (asi funciona el underwriting real).
    rejection_reasons = evaluate_hard_rules(client_df.iloc[0].to_dict(), config)
    if rejection_reasons:
        return ScoreResponse(
            decision="RECHAZAR",
            stage="reglas_duras",
            rejection_reasons=rejection_reasons,
        )

    # Capa 2: modelo de ML + explicacion, solo si paso las reglas duras.
    client_encoded = _encode_client(client_df)
    explanation = explain_single_client(explainer, model, client_encoded)

    prob = explanation["prediction"]
    decision = "RECHAZAR" if prob >= DECISION_THRESHOLD else "APROBAR"
    top_contributions = dict(list(explanation["contributions"].items())[:5])

    return ScoreResponse(
        decision=decision,
        stage="modelo",
        probability_of_default=prob,
        base_value=explanation["base_value"],
        top_contributions=top_contributions,
    )
