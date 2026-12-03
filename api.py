"""FastAPI prediction server for Customer Churn ML model."""

from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from churn_pipeline import make_synthetic_churn_data, train_and_evaluate

app = FastAPI(title="Customer Churn Predictor", version="1.0.0")
MODEL, METRICS = train_and_evaluate(make_synthetic_churn_data())


class CustomerFeatures(BaseModel):
    tenure: int
    monthly_spend: float
    support_tickets: int
    plan: str


@app.get("/metrics")
def get_metrics():
    return METRICS


@app.post("/predict")
def predict(features: CustomerFeatures):
    df = pd.DataFrame([features.model_dump()])
    prob = float(MODEL.predict_proba(df)[0][1])
    return {"churn_probability": round(prob, 4), "high_risk": prob >= 0.5}
