from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.features.build_features import add_derived_features
from src.models.decision_rule import decide, load_calibrated_thresholds

MODEL_PATH = "models/model.pkl"
SCALER_PATH = "models/scaler.pkl"
FEATURE_NAMES_PATH = "models/feature_names.pkl"

_artifacts: dict = {}


class ClientData(BaseModel):
    
    RevolvingUtilizationOfUnsecuredLines: float = Field(..., ge=0)
    age: float = Field(..., gt=0, le=120)
    NumberOfTime30_59DaysPastDueNotWorse: float = Field(
        ..., ge=0, alias="NumberOfTime30-59DaysPastDueNotWorse"
    )
    DebtRatio: float = Field(..., ge=0)
    MonthlyIncome: float = Field(..., ge=0)
    NumberOfOpenCreditLinesAndLoans: float = Field(..., ge=0)
    NumberOfTimes90DaysLate: float = Field(..., ge=0)
    NumberRealEstateLoansOrLines: float = Field(..., ge=0)
    NumberOfTime60_89DaysPastDueNotWorse: float = Field(
        ..., ge=0, alias="NumberOfTime60-89DaysPastDueNotWorse"
    )
    NumberOfDependents: float = Field(..., ge=0)

    model_config = {"populate_by_name": True}


class PredictionResponse(BaseModel):
    probability_default: float
    decision: str


def _load_artifacts() -> dict:
    return {
        "model": joblib.load(MODEL_PATH),
        "scaler": joblib.load(SCALER_PATH),
        "feature_names": joblib.load(FEATURE_NAMES_PATH),
        "decision_thresholds": load_calibrated_thresholds(),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    _artifacts.update(_load_artifacts())
    yield
    _artifacts.clear()


app = FastAPI(title="Credit Scoring API", lifespan=lifespan)


def _build_feature_row(raw: dict, feature_names: list[str]) -> pd.DataFrame:
    
    df = pd.DataFrame([raw])
    df = add_derived_features(df)
    age_group_value = str(df["age_group"].iloc[0])

    row = {}
    for col in feature_names:
        if col in df.columns:
            row[col] = df[col].iloc[0]
        elif col.startswith("age_group_"):
            row[col] = 1 if col == f"age_group_{age_group_value}" else 0
        else:
            row[col] = 0

    return pd.DataFrame([row])[feature_names]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(client: ClientData) -> PredictionResponse:
    raw = client.model_dump(by_alias=True)

    X = _build_feature_row(raw, _artifacts["feature_names"])
    X_scaled = pd.DataFrame(
        _artifacts["scaler"].transform(X),
        columns=X.columns,
    )

    proba = float(_artifacts["model"].predict_proba(X_scaled)[0, 1])
    decision = decide(proba, _artifacts["decision_thresholds"])

    return PredictionResponse(probability_default=round(proba, 4), decision=decision)