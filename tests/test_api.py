"""FastAPI inference service, scored with the committed demand-model artifacts."""

import pytest
from fastapi.testclient import TestClient

from src.api.app import app

ROW = {"articleType": "Tshirts", "gender": "Men", "catalog_season": "Summer", "current_season": "Fall",
       "base_price": 30.0, "christmas_flag": 0, "simulation_week": 90, "relative_price": 1.0}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_reports_loaded_model(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is True


def test_single_prediction_is_non_negative(client):
    body = client.post("/predict", json=ROW).json()
    assert body["predicted_demand"] >= 0 and body["relative_price"] == 1.0


def test_selling_price_is_converted_to_relative_price(client):
    row = {**ROW, "relative_price": None, "selling_price": 27.0}
    assert client.post("/predict", json=row).json()["relative_price"] == pytest.approx(0.9)


def test_missing_price_is_rejected(client):
    row = {k: v for k, v in ROW.items() if k != "relative_price"}
    assert client.post("/predict", json=row).status_code == 422


def test_batch_returns_one_prediction_per_row(client):
    rows = [ROW, {**ROW, "articleType": "Watches"}, {**ROW, "relative_price": 0.8}]
    assert len(client.post("/predict/batch", json={"rows": rows}).json()["predictions"]) == 3


def test_christmas_lift_is_positive(client):
    body = client.post("/predict/christmas-lift", json=ROW).json()
    assert body["christmas_lift"] == pytest.approx(body["predicted_demand_on"] - body["predicted_demand_off"])
    assert body["christmas_lift"] > 0


def test_demand_falls_as_price_rises(client):
    scenarios = client.post("/predict/price-scenarios", json=ROW).json()["scenarios"]
    assert [s["relative_price"] for s in scenarios] == [0.97, 1.0, 1.03]
    demand = [s["predicted_demand"] for s in scenarios]
    assert demand[0] > demand[1] > demand[2]
