"""Tests for the API. Run from the project folder with: pytest"""
import numpy as np
from fastapi.testclient import TestClient

from app import LATEST, LATEST_RISK, MODEL, app
from predict_week import risk_scores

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


def test_ping():
    """/ping answers 'pong'."""
    response = client.get("/ping")
    assert response.status_code == 200
    assert response.json() == "pong"


def test_metrics_count_requests_and_errors():
    """/metrics counts each request, and counts a bad input as a 4xx error."""
    before = client.get("/metrics").json()
    client.get("/health")
    client.post("/predict", json={"features": {"banana": 1}})
    after = client.get("/metrics").json()
    assert after["traffic"]["requests_total"] == before["traffic"]["requests_total"] + 2
    assert after["errors"]["client_errors_4xx"] == before["errors"]["client_errors_4xx"] + 1
    assert after["latency_ms"]["p95"] >= 0


def test_cached_forecast_matches_fresh_scores():
    """The forecast cached at start-up equals scoring the week again from scratch."""
    assert np.allclose(LATEST_RISK, risk_scores(LATEST, MODEL))
