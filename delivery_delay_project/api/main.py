"""FastAPI backend for the Delivery Delay Predictor.

Run from the project folder (delivery_delay_project/):
    uvicorn api.main:app --reload
Docs open at http://127.0.0.1:8000/docs
"""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best_model.joblib"
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    yield
    state.clear()


app = FastAPI(title="Delivery Delay API", version="1.0.0", lifespan=lifespan)


class DeliveryInput(BaseModel):
    distance_km: float = Field(..., ge=0.5, le=100)
    driver_rating: float = Field(..., ge=1, le=5)
    vehicle_type: Literal["Bike", "Scooter", "Car", "Van"]
    traffic_level: Literal["Low", "Medium", "High"]
    weather_condition: Literal["Clear", "Cloudy", "Rainy", "Foggy", "Stormy"]
    delivery_priority: Literal["Low", "Standard", "Express"]


class Prediction(BaseModel):
    delay_probability: float
    status: Literal["DELAYED", "ON_TIME"]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": state.get("model") is not None}


@app.post("/predict", response_model=Prediction)
def predict(item: DeliveryInput):
    model = state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    prob = float(model.predict_proba(pd.DataFrame([item.model_dump()]))[0, 1])
    return Prediction(delay_probability=round(prob, 4), status="DELAYED" if prob >= 0.5 else "ON_TIME")