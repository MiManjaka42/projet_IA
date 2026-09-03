"""
API FastAPI de scoring crédit.

Pourquoi FastAPI : validation automatique des entrées (via Pydantic),
documentation interactive générée automatiquement (/docs), et performances
suffisantes pour un usage de scoring en temps réel.

RÈGLE D'OR : le flux reproduit ici doit être IDENTIQUE à celui de
l'entraînement (src/features/build_features.py), sinon le modèle reçoit
des données dans un format différent de celui sur lequel il a appris
(bug classique de mise en production). Concrètement :
  1. Mêmes features dérivées, calculées avec la même logique
     (add_derived_features, importée directement depuis build_features.py
     plutôt que dupliquée ici, pour éviter toute divergence future).
  2. Même ensemble et même ORDRE de colonnes (models/feature_names.pkl,
     sauvegardé par build_features.py après encodage).
  3. Même scaler (models/scaler.pkl, fit uniquement sur X_train à
     l'entraînement, jamais refit ici).

Piège à éviter : générer les colonnes one-hot (age_group_*) avec
pd.get_dummies() sur une seule ligne ne produirait QUE la colonne
correspondant à la tranche d'âge de ce client, pas toutes celles vues à
l'entraînement (ex: si le client a 40 ans, seule "age_group_36-45"
existerait, pas "age_group_26-35" etc.) -> ValueError "feature names
should match those passed during fit". On aligne donc manuellement sur
feature_names plutôt que d'utiliser get_dummies ici.

Lancement :
    uvicorn src.api.main:app --reload --port 8000

Test manuel :
    curl -X POST http://localhost:8000/predict \\
      -H "Content-Type: application/json" \\
      -d '{"RevolvingUtilizationOfUnsecuredLines": 0.35, "age": 42,
           "NumberOfTime30-59DaysPastDueNotWorse": 0, "DebtRatio": 0.28,
           "MonthlyIncome": 4500, "NumberOfOpenCreditLinesAndLoans": 6,
           "NumberOfTimes90DaysLate": 0, "NumberRealEstateLoansOrLines": 1,
           "NumberOfTime60-89DaysPastDueNotWorse": 0, "NumberOfDependents": 1}'
"""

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
    """Les 10 features brutes du dataset "Give Me Some Credit", avec
    validation Pydantic (mêmes contraintes que les valeurs plausibles
    identifiées lors de l'EDA)."""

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
    """Charge modèle, scaler et noms de features UNE SEULE FOIS au
    démarrage, pas à chaque requête (performance)."""
    return {
        "model": joblib.load(MODEL_PATH),
        "scaler": joblib.load(SCALER_PATH),
        "feature_names": joblib.load(FEATURE_NAMES_PATH),
        "decision_thresholds": load_calibrated_thresholds(),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Équivalent moderne de @app.on_event("startup") (déprécié depuis
    # FastAPI 0.93+) : mêmes garanties (chargement unique au démarrage).
    _artifacts.update(_load_artifacts())
    yield
    _artifacts.clear()


app = FastAPI(title="Credit Scoring API", lifespan=lifespan)


def _build_feature_row(raw: dict, feature_names: list[str]) -> pd.DataFrame:
    """Reproduit exactement le pipeline de build_features.py pour une
    seule ligne, puis aligne le résultat sur feature_names (plutôt que sur
    pd.get_dummies, voir avertissement en tête de fichier)."""

    df = pd.DataFrame([raw])
    df = add_derived_features(df)  # même logique que l'entraînement
    age_group_value = str(df["age_group"].iloc[0])

    row = {}
    for col in feature_names:
        if col in df.columns:
            row[col] = df[col].iloc[0]
        elif col.startswith("age_group_"):
            row[col] = 1 if col == f"age_group_{age_group_value}" else 0
        else:
            # Ne devrait jamais arriver si feature_names.pkl est à jour
            # par rapport à add_derived_features ; filet de sécurité.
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
        _artifacts["scaler"].transform(X),  # même scaler qu'à l'entraînement
        columns=X.columns,
    )

    proba = float(_artifacts["model"].predict_proba(X_scaled)[0, 1])
    decision = decide(proba, _artifacts["decision_thresholds"])

    return PredictionResponse(probability_default=round(proba, 4), decision=decision)