
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np

from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from backend.database import engine, Base, get_db
from backend import models


# ==========================================
# 1. CREATE DATABASE TABLES
# ==========================================

Base.metadata.create_all(bind=engine)


# ==========================================
# 2. CREATE FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="AI SRE Incident Detection Platform",
    description="An AI-powered anomaly detection API",
    version="1.1.0"
)


# ==========================================
# 3. LOAD TRAINED ML MODEL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "ml" / "isolation_forest_pipeline.pkl"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"ML model not found at: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

print("ML model loaded successfully!")


# ==========================================
# 4. INCIDENT SEVERITY CLASSIFICATION
# ==========================================

def classify_severity(anomaly_score):

    if anomaly_score <= -0.20:
        return "critical"

    elif anomaly_score <= -0.15:
        return "high"

    elif anomaly_score <= -0.10:
        return "medium"

    else:
        return "low"


# ==========================================
# 5. INPUT DATA VALIDATION
# ==========================================

class PredictionRequest(BaseModel):

    features: list[float] = Field(
        ...,
        min_length=30,
        max_length=30,
        description="Exactly 30 numerical feature values"
    )

    @field_validator("features")
    @classmethod
    def validate_features(cls, values):

        if not all(np.isfinite(value) for value in values):
            raise ValueError(
                "Feature values must be finite numbers."
            )

        return values


# ==========================================
# 6. INCIDENT STATUS VALIDATION
# ==========================================

class IncidentStatusUpdate(BaseModel):

    status: str

    @field_validator("status")
    @classmethod
    def validate_status(cls, value):

        allowed_statuses = [
            "open",
            "investigating",
            "resolved"
        ]

        if value not in allowed_statuses:
            raise ValueError(
                "Status must be open, investigating, or resolved."
            )

        return value


# ==========================================
# 7. HOME ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Welcome to AI SRE Incident Detection Platform",
        "status": "Running"
    }


# ==========================================
# 8. HEALTH CHECK
# ==========================================

@app.get("/health")
def health_check():

    return {
        "status": "Healthy",
        "model_loaded": True
    }


# ==========================================
# 9. ANOMALY PREDICTION
# ==========================================

@app.post("/predict")
def predict_anomaly(
    data: PredictionRequest,
    db: Session = Depends(get_db)
):

    input_data = np.array(
        data.features,
        dtype=float
    ).reshape(1, 30)

    try:

        prediction = int(
            model.predict(input_data)[0]
        )

        anomaly_score = float(
            model.decision_function(input_data)[0]
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )

    # Normal observation
    if prediction == 1:

        return {
            "prediction": "Normal",
            "anomaly_score": round(anomaly_score, 6),
            "status": "No anomaly detected",
            "incident": None
        }

    # Anomaly detected
    incident_id = f"INC-{uuid4().hex[:8].upper()}"

    severity = classify_severity(anomaly_score)

    new_incident = models.Incident(
        incident_id=incident_id,
        anomaly_score=anomaly_score,
        severity=severity,
        status="open"
    )

    try:

        db.add(new_incident)
        db.commit()
        db.refresh(new_incident)

    except Exception as error:

        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=f"Failed to save incident: {str(error)}"
        )

    return {
        "prediction": "Anomaly",
        "anomaly_score": round(anomaly_score, 6),
        "status": "Potential incident detected",
        "incident": {
            "incident_id": new_incident.incident_id,
            "severity": new_incident.severity,
            "status": new_incident.status,
            "created_at": new_incident.created_at.isoformat()
        }
    }


# ==========================================
# 10. GET ALL INCIDENTS
# ==========================================

@app.get("/incidents")
def get_incidents(
    db: Session = Depends(get_db)
):

    incidents = (
        db.query(models.Incident)
        .order_by(models.Incident.created_at.desc())
        .all()
    )

    return incidents


# ==========================================
# 11. GET INCIDENT BY DATABASE ID
# ==========================================

@app.get("/incidents/{incident_db_id}")
def get_incident(
    incident_db_id: int,
    db: Session = Depends(get_db)
):

    incident = (
        db.query(models.Incident)
        .filter(models.Incident.id == incident_db_id)
        .first()
    )

    if incident is None:

        raise HTTPException(
            status_code=404,
            detail="Incident not found"
        )

    return incident


# ==========================================
# 12. UPDATE INCIDENT STATUS
# ==========================================

@app.patch("/incidents/{incident_db_id}/status")
def update_incident_status(
    incident_db_id: int,
    data: IncidentStatusUpdate,
    db: Session = Depends(get_db)
):

    incident = (
        db.query(models.Incident)
        .filter(models.Incident.id == incident_db_id)
        .first()
    )

    if incident is None:

        raise HTTPException(
            status_code=404,
            detail="Incident not found"
        )

    incident.status = data.status

    try:

        db.commit()
        db.refresh(incident)

    except Exception as error:

        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=f"Failed to update incident: {str(error)}"
        )

    return {
        "message": "Incident status updated successfully",
        "incident_id": incident.incident_id,
        "status": incident.status
    }
