
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal
from pathlib import Path
import pandas as pd
import joblib
import json

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(
    BASE_DIR / "models" / "claimriskiq_model.pkl"
)

with open(BASE_DIR / "models" / "model_metadata.json") as f:
    metadata = json.load(f)

app = FastAPI(
    title="ClaimRiskIQ Denial Predictive Analytics",
    version="1.0"
)

class Claim(BaseModel):
    claim_amount: float = Field(ge=0, allow_inf_nan=False)
    missing_auth: Literal[0, 1]
    eligibility_verified: Literal[0, 1]
    coding_error: Literal[0, 1]

def predict_claims(claims):
    df = pd.DataFrame([c.model_dump() for c in claims])
    df = df[metadata["features"]]

    probabilities = model.predict_proba(df)[:, 1]
    threshold = metadata["threshold"]

    results = []

    for probability in probabilities:
        probability = float(probability)

        results.append({
            "denial_probability": round(probability, 4),
            "prediction": (
                "Denial Risk"
                if probability >= threshold
                else "Not Flagged"
            ),
            "model": metadata["model"]
        })

    return results

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "application": "ClaimRiskIQ",
        "model": metadata["model"]
    }

@app.get("/model-info")
def model_info():
    return metadata

@app.post("/predict")
def predict(claim: Claim):
    return predict_claims([claim])[0]

@app.post("/predict-batch")
def predict_batch(claims: list[Claim]):
    if not claims:
        return []
    return predict_claims(claims)
