"""Tests for the API. Run from the project folder with: pytest"""
from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_health():
    """The health check answers 200 and 'ok'."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_risk_returns_top_cells():
    """/risk returns the number of cells asked for, riskiest first."""
    response = client.get("/risk?top=5")
    assert response.status_code == 200
    risks = [cell["risk"] for cell in response.json()["top_cells"]]
    assert len(risks) == 5
    assert risks == sorted(risks, reverse=True)


def test_predict_valid_input():
    """A valid cell-week gets a risk between 0 and 1."""
    body = {"week_start": "2026-09-07", "province": "Central Kalimantan",
            "features": {"fires": 3, "fires_last_4w": 12}}
    response = client.post("/predict", json=body)
    assert response.status_code == 200
    assert 0 <= response.json()["risk"] <= 1


def test_unknown_input_is_rejected():
    """An input the model doesn't know is refused with error 400."""
    response = client.post("/predict", json={"features": {"banana": 1}})
    assert response.status_code == 400
