from fastapi.testclient import TestClient

from api.main import app

SAMPLE = {
    "distance_km": 12, "driver_rating": 4.3, "vehicle_type": "Bike",
    "traffic_level": "Low", "weather_condition": "Clear", "delivery_priority": "Standard",
}


def test_health():
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200


def test_predict_ok():
    with TestClient(app) as c:
        r = c.post("/predict", json=SAMPLE)
        assert r.status_code == 200
        assert 0 <= r.json()["delay_probability"] <= 1


def test_predict_rejects_bad_input():
    with TestClient(app) as c:
        assert c.post("/predict", json={**SAMPLE, "traffic_level": "Insane"}).status_code == 422