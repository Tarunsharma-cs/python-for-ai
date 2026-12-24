import json
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app

OPTIONS = json.loads((Path(__file__).resolve().parent.parent / "reports" / "feature_options.json").read_text())
SAMPLE = {
    "distance_km": 8, "agent_age": 30, "agent_rating": 4.5, "order_hour": 18, "order_weekday": 4,
    "weather": OPTIONS["weather"][0], "traffic": OPTIONS["traffic"][0], "vehicle": OPTIONS["vehicle"][0],
    "area": OPTIONS["area"][0], "category": OPTIONS["category"][0],
}


def test_health():
    with TestClient(app) as c:
        assert c.get("/health").json()["model_loaded"] is True


def test_predict_ok():
    with TestClient(app) as c:
        r = c.post("/predict", json=SAMPLE)
        assert r.status_code == 200
        assert 0 <= r.json()["delay_probability"] <= 1


def test_predict_rejects_unknown_category():
    with TestClient(app) as c:
        assert c.post("/predict", json={**SAMPLE, "traffic": "Insane"}).status_code == 422


def test_predict_rejects_out_of_range():
    with TestClient(app) as c:
        assert c.post("/predict", json={**SAMPLE, "agent_rating": 9}).status_code == 422