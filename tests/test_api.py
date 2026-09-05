import pytest
from fastapi.testclient import TestClient

from src.api.main import app

VALID_PAYLOAD = {
    "RevolvingUtilizationOfUnsecuredLines": 0.35,
    "age": 42,
    "NumberOfTime30-59DaysPastDueNotWorse": 0,
    "DebtRatio": 0.28,
    "MonthlyIncome": 4500,
    "NumberOfOpenCreditLinesAndLoans": 6,
    "NumberOfTimes90DaysLate": 0,
    "NumberRealEstateLoansOrLines": 1,
    "NumberOfTime60-89DaysPastDueNotWorse": 0,
    "NumberOfDependents": 1,
}

HIGH_RISK_PAYLOAD = {
    "RevolvingUtilizationOfUnsecuredLines": 0.95,
    "age": 30,
    "NumberOfTime30-59DaysPastDueNotWorse": 5,
    "DebtRatio": 0.9,
    "MonthlyIncome": 1500,
    "NumberOfOpenCreditLinesAndLoans": 2,
    "NumberOfTimes90DaysLate": 3,
    "NumberRealEstateLoansOrLines": 0,
    "NumberOfTime60-89DaysPastDueNotWorse": 2,
    "NumberOfDependents": 3,
}


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health_returns_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_valid_client_returns_probability_and_decision(client):
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200

    body = response.json()
    assert 0.0 <= body["probability_default"] <= 1.0
    assert body["decision"] in {"accordé", "accordé sous condition", "refusé"}


def test_predict_high_risk_client_is_more_likely_rejected(client):

    response_normal = client.post("/predict", json=VALID_PAYLOAD)
    response_high_risk = client.post("/predict", json=HIGH_RISK_PAYLOAD)

    assert response_normal.status_code == 200
    assert response_high_risk.status_code == 200

    proba_normal = response_normal.json()["probability_default"]
    proba_high_risk = response_high_risk.json()["probability_default"]

    assert proba_high_risk > proba_normal


def test_predict_rejects_invalid_age(client):
    invalid_payload = {**VALID_PAYLOAD, "age": -5}
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422


def test_predict_rejects_missing_field(client):
    incomplete_payload = {
        k: v for k, v in VALID_PAYLOAD.items() if k != "MonthlyIncome"
    }
    response = client.post("/predict", json=incomplete_payload)
    assert response.status_code == 422