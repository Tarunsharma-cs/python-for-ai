"""FastAPI backend for the Delivery Delay Predictor (real-data model).

Run from the project folder (delivery_delay_project/):
    uvicorn api.main:app --reload
Docs open at http://127.0.0.1:8000/docs
"""
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"
OPTIONS_PATH = ROOT / "reports" / "feature_options.json"
FEATURES = ["distance_km", "agent_age", "agent_rating", "order_hour", "order_weekday",
            "weather", "traffic", "vehicle", "area", "category"]
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    state["options"] = json.loads(OPTIONS_PATH.read_text()) if OPTIONS_PATH.exists() else {}
    yield
    state.clear()


app = FastAPI(title="Delivery Delay API", version="2.0.0", lifespan=lifespan)


class DeliveryInput(BaseModel):
    distance_km: float = Field(..., ge=0.1, le=100)
    agent_age: int = Field(..., ge=18, le=70)
    agent_rating: float = Field(..., ge=1, le=5)
    order_hour: int = Field(..., ge=0, le=23)
    order_weekday: int = Field(..., ge=0, le=6, description="0 = Monday ... 6 = Sunday")
    weather: str
    traffic: str
    vehicle: str
    area: str
    category: str


class Prediction(BaseModel):
    delay_probability: float
    status: Literal["DELAYED", "ON_TIME"]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": state.get("model") is not None}


@app.get("/options")
def options():
    """The category values the model was trained on."""
    return state.get("options", {})


@app.post("/predict", response_model=Prediction)
def predict(item: DeliveryInput):
    model = state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    for field, allowed in state.get("options", {}).items():
        if field in item.model_fields_set and isinstance(allowed, list) and getattr(item, field, None) not in allowed:
            raise HTTPException(status_code=422, detail=f"{field} must be one of {allowed}")
    prob = float(model.predict_proba(pd.DataFrame([item.model_dump()])[FEATURES])[0, 1])
    return Prediction(delay_probability=round(prob, 4), status="DELAYED" if prob >= 0.5 else "ON_TIME")