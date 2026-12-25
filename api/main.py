"""
Scoring API with explanation included (FastAPI).
Run: uvicorn api.main:app --reload
Requires training the models on real data first:
python pipeline.py --config config/give_me_some_credit.yaml
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.schemas import ClientRequest, ScoreResponse
from credit_risk.config import load_config
from credit_risk.scoring import SERVING_CONFIG, Scorer

scorer = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global scorer
    scorer = Scorer(load_config(SERVING_CONFIG))
    yield


app = FastAPI(title="Credit Risk Scoring API", version="2.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    """Same 422 as FastAPI's default but without echoing the input: values
    like Infinity cannot be written as JSON and would turn into a 500."""
    errors = [{k: v for k, v in e.items() if k != "input"} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score", response_model=ScoreResponse)
def score_client(client: ClientRequest):
    result = scorer.score(client.model_dump())
    contributions = result.pop("contributions", None)
    if contributions is not None:
        result["top_contributions"] = dict(list(contributions.items())[:5])
    return ScoreResponse(**result)
