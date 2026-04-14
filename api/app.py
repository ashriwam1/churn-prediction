# ============================================================
# FILE: api/app.py
# PURPOSE: Deploy the churn model as a REST API using FastAPI
# PHASE: 7 - Deployment
# ============================================================

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np
import pandas as pd
import torch
import uvicorn
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

# -------------------------------------------------------
# WHAT: FastAPI is a modern Python web framework for APIs
# WHY:  It's faster than Flask, has auto-generated docs
#       (Swagger UI at /docs), and uses Python type hints
#       for automatic input validation.
# INTERVIEW: 'I deployed the model as a REST API using FastAPI.
#             This means any application — web, mobile, or
#             internal dashboard — can send customer data and
#             get a churn prediction in real time. I used Pydantic
#             for automatic input validation, so bad requests are
#             rejected before they reach the model.'
# -------------------------------------------------------

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts the probability of customer churn using ML models",
    version="1.0.0"
)


# ============================================================
# INPUT SCHEMA
# WHY: Pydantic BaseModel validates & documents input automatically
# ============================================================
class CustomerData(BaseModel):
    gender: int               = Field(..., ge=0, le=1,  description="0=Female, 1=Male")
    SeniorCitizen: int        = Field(..., ge=0, le=1)
    Partner: int              = Field(..., ge=0, le=1,  description="0=No, 1=Yes")
    Dependents: int           = Field(..., ge=0, le=1)
    tenure: int               = Field(..., ge=0,        description="Months with company")
    PhoneService: int         = Field(..., ge=0, le=1)
    PaperlessBilling: int     = Field(..., ge=0, le=1)
    MonthlyCharges: float     = Field(..., ge=0,        description="Monthly charge in USD")
    TotalCharges: float       = Field(..., ge=0)
    charges_per_month_ratio: float = Field(..., ge=0)
    tenure_group: int         = Field(..., ge=0, le=3)
    is_high_value: int        = Field(..., ge=0, le=1)

    class Config:
        json_schema_extra = {
            "example": {
                "gender": 1,
                "SeniorCitizen": 0,
                "Partner": 1,
                "Dependents": 0,
                "tenure": 24,
                "PhoneService": 1,
                "PaperlessBilling": 1,
                "MonthlyCharges": 75.5,
                "TotalCharges": 1812.0,
                "charges_per_month_ratio": 3.1,
                "tenure_group": 1,
                "is_high_value": 1
            }
        }


# ============================================================
# RESPONSE SCHEMA
# ============================================================
class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: int         # 0 = No Churn, 1 = Churn
    risk_level: str               # Low / Medium / High
    recommendation: str


# Load model once at startup (not on every request — that would be slow)
model = None

@app.on_event("startup")
def load_model():
    global model
    model_path = os.path.join("..", "models", "XGBoost.pkl")
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        print("✅ Model loaded successfully")
    else:
        print("⚠️  Model file not found — run train_sklearn.py first")


# ============================================================
# ENDPOINTS
# ============================================================

@app.get("/")
def root():
    """Health check endpoint"""
    return {
        "status": "running",
        "message": "Customer Churn Prediction API is live 🚀",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict_churn(customer: CustomerData):
    """
    Predict churn probability for a single customer.

    - **churn_probability**: Float between 0 and 1
    - **churn_prediction**: 0 = Will NOT churn, 1 = Will churn
    - **risk_level**: Low (<30%), Medium (30-60%), High (>60%)
    - **recommendation**: Business action to take
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training first.")

    # Convert input to array
    features = np.array([[
        customer.gender, customer.SeniorCitizen, customer.Partner,
        customer.Dependents, customer.tenure, customer.PhoneService,
        customer.PaperlessBilling, customer.MonthlyCharges,
        customer.TotalCharges, customer.charges_per_month_ratio,
        customer.tenure_group, customer.is_high_value
    ]])

    # Predict
    churn_prob = float(model.predict_proba(features)[0][1])
    churn_pred = int(churn_prob >= 0.5)

    # Business risk logic
    if churn_prob < 0.3:
        risk_level = "Low"
        recommendation = "No immediate action needed. Continue standard engagement."
    elif churn_prob < 0.6:
        risk_level = "Medium"
        recommendation = "Consider a loyalty offer or personalized outreach."
    else:
        risk_level = "High"
        recommendation = "Urgent: Offer a retention discount or escalate to retention team."

    return PredictionResponse(
        churn_probability=round(churn_prob, 4),
        churn_prediction=churn_pred,
        risk_level=risk_level,
        recommendation=recommendation
    )


@app.post("/predict/batch")
def predict_batch(customers: list[CustomerData]):
    """Predict churn for multiple customers at once"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    results = []
    for customer in customers:
        result = predict_churn(customer)
        results.append(result)
    return {"predictions": results, "total": len(results)}


if __name__ == "__main__":
    # Run the API server
    # Visit http://localhost:8000/docs for auto-generated Swagger UI
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
