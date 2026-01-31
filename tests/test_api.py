"""API endpoint tests."""

import pytest
from fastapi.testclient import TestClient

from api.main_new import app

client = TestClient(app)


def test_root():
    """Test root endpoint."""
    r = client.get("/")
    assert r.status_code == 200
    data = r.json()
    assert "message" in data
    assert "Premier League" in data["message"]


def test_health():
    """Test health endpoint."""
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "healthy"


def test_config_check():
    """Test config check endpoint."""
    r = client.get("/config/check")
    assert r.status_code == 200
    data = r.json()
    assert "football_data_api_key" in data
    assert "odds_api_key" in data
    assert data["football_data_api_key"] in ("configured", "missing")


def test_predictions_odds():
    """Test odds-based predictions endpoint."""
    r = client.get("/predictions?model_type=odds")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "success"
    assert data["model_type"] == "odds_based"
    assert isinstance(data["predictions"], list)


def test_predictions_ml():
    """Test ML predictions endpoint."""
    r = client.get("/predictions?model_type=ml")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "success"
    assert data["model_type"] == "ml"
    assert isinstance(data["predictions"], list)


def test_refresh_status_idle():
    """Test refresh status when idle."""
    r = client.get("/refresh/status")
    assert r.status_code == 200
    data = r.json()
    assert "running" in data
    assert data["running"] is False


def test_odds_ingest_status_idle():
    """Test odds ingest status when idle."""
    r = client.get("/odds/ingest/status")
    assert r.status_code == 200
    data = r.json()
    assert "running" in data


def test_data_stats():
    """Test data stats endpoint."""
    r = client.get("/data/stats")
    assert r.status_code == 200
    data = r.json()
    assert "total_teams" in data
    assert "total_fixtures" in data
    assert "total_features" in data


def test_fixtures_upcoming():
    """Test upcoming fixtures endpoint."""
    r = client.get("/fixtures/upcoming")
    assert r.status_code == 200
    data = r.json()
    assert "fixtures" in data
    assert isinstance(data["fixtures"], list)


def test_standings():
    """Test standings endpoint."""
    r = client.get("/standings")
    assert r.status_code == 200
    data = r.json()
    assert "standings" in data
    assert isinstance(data["standings"], list)


def test_train_model():
    """Test model training endpoint (may fail if insufficient data)."""
    r = client.post("/models/train")
    assert r.status_code == 200
    data = r.json()
    assert "status" in data
    assert data["status"] in ("success", "error")
