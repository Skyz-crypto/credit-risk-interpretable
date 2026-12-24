"""
Scoring API with explanation included (FastAPI).
Run: uvicorn api.main:app --reload
Requires running `python pipeline.py` first to generate the artifacts in
models/.
"""
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
import shap
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.schemas import ClientRequest, ScoreResponse
from src.data.load_data import load_config
from src.interpretability.shap_explainer import explain_single_client
from src.rules.hard_rules import evaluate_hard_rules
from src.utils.financial import calculate_debt_to_income

DECISION_THRESHOLD = 0.5

model = None
explainer = None
encoded_columns = None
preprocessor = None
config = None


def load_artifacts():
    global model, explainer, encoded_columns, preprocessor, config
    config = load_config()
    models_dir = Path(config["paths"]["model_output_dir"])
    model = joblib.load(models_dir / "xgboost_model.joblib")
    encoded_columns = joblib.load(models_dir / "encoded_columns.joblib")
    preprocessor = joblib.load(models_dir / "preprocessor.joblib")
    explainer = shap.TreeExplainer(model)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield


app = FastAPI(title="Credit Risk Scoring API", version="1.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    """Same 422 as FastAPI's default but without echoing the input: values
    like Infinity cannot be written as JSON and would turn into a 500."""
    errors = [{k: v for k, v in e.items() if k != "input"} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})


def _encode_client(client_df: pd.DataFrame) -> pd.DataFrame:
    """Applies the same cleaning and one-hot encoding used in training and
    aligns the columns (same order, missing columns = 0)."""
    encoded = pd.get_dummies(preprocessor.transform(client_df))
    encoded = encoded.reindex(columns=encoded_columns, fill_value=0)
    return encoded


def _build_client_frame(client: ClientRequest) -> pd.DataFrame:
    """Builds the model input DataFrame. debt_to_income is NEVER taken
    directly from the request: it is always calculated from the income, the
    amount and term of the requested loan (plus existing debt), so it is
    impossible to request an unpayable loan and have the model see it with a
    made-up low DTI."""
    data = client.model_dump()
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

    # Layer 1: hard rules. If any is broken, reject without running the
    # model (this is how real underwriting works).
    rejection_reasons = evaluate_hard_rules(client_df.iloc[0].to_dict(), config)
    if rejection_reasons:
        return ScoreResponse(
            decision="REJECT",
            stage="hard_rules",
            rejection_reasons=rejection_reasons,
        )

    # Layer 2: ML model + explanation, only if the hard rules passed.
    client_encoded = _encode_client(client_df)
    explanation = explain_single_client(explainer, model, client_encoded)

    prob = explanation["prediction"]
    decision = "REJECT" if prob >= DECISION_THRESHOLD else "APPROVE"
    top_contributions = dict(list(explanation["contributions"].items())[:5])

    return ScoreResponse(
        decision=decision,
        stage="model",
        probability_of_default=prob,
        base_value=explanation["base_value"],
        top_contributions=top_contributions,
    )
