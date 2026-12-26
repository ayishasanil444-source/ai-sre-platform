
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone

import joblib
import numpy as np

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from backend.database import engine, Base, get_db
from backend import models
from backend.system_metrics import router as system_metrics_router


# --------------------------------------------------
# 1. Database initialization
# --------------------------------------------------

Base.metadata.create_all(bind=engine)


# --------------------------------------------------
# 2. FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="AI SRE Incident Detection Platform",
    description="AI-powered infrastructure anomaly detection and incident investigation API",
    version="2.0.0"
)


# --------------------------------------------------
# 3. CORS configuration
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# 4. Load original SMD machine learning model
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "ml" / "isolation_forest_pipeline.pkl"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"ML model not found at: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

print("Original SMD ML model loaded successfully!")


# --------------------------------------------------
# 5. Original SMD feature-column mapping
# --------------------------------------------------

ORIGINAL_SMD_COLUMNS = [
    0, 1, 2, 3, 5, 6, 8, 9, 10, 11,
    12, 13, 14, 15, 18, 19, 20, 21, 22,
    23, 24, 25, 27, 29, 30, 31, 32, 33,
    34, 35
]

EXPECTED_FEATURE_COUNT = 30

MIN_STD = 1e-8


# --------------------------------------------------
# 6. Severity classification
# --------------------------------------------------

def classify_severity(anomaly_score):

    if anomaly_score <= -0.20:
        return "critical"

    elif anomaly_score <= -0.15:
        return "high"

    elif anomaly_score <= -0.10:
        return "medium"

    else:
        return "low"


# --------------------------------------------------
# 7. Request validation models
# --------------------------------------------------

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


class IncidentStatusUpdate(BaseModel):

    status: str

    resolution_notes: str | None = None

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

    @field_validator("resolution_notes")
    @classmethod
    def validate_resolution_notes(cls, value):

        if value is not None:
            value = value.strip()

            if len(value) > 5000:
                raise ValueError(
                    "Resolution notes cannot exceed 5000 characters."
                )

        return value


# --------------------------------------------------
# 8. Home endpoint
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Welcome to AI SRE Incident Detection Platform",
        "status": "Running",
        "version": "2.0.0"
    }


# --------------------------------------------------
# 9. Health endpoint
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "Healthy",
        "model_loaded": model is not None
    }


# --------------------------------------------------
# 10. Original SMD anomaly prediction endpoint
# --------------------------------------------------

@app.post("/predict")
def predict_anomaly(
    data: PredictionRequest,
    db: Session = Depends(get_db)
):

    input_data = np.array(
        data.features,
        dtype=float
    ).reshape(1, EXPECTED_FEATURE_COUNT)

    try:

        prediction = int(model.predict(input_data)[0])

        anomaly_score = float(
            model.decision_function(input_data)[0]
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )

    if prediction == 1:

        return {
            "prediction": "Normal",
            "anomaly_score": round(anomaly_score, 6),
            "status": "No anomaly detected",
            "incident": None
        }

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
        db.flush()

        feature_records = []

        for feature_index, feature_value in enumerate(data.features):

            feature_record = models.IncidentFeature(
                incident_id=new_incident.id,
                feature=feature_index,
                feature_value=float(feature_value)
            )

            feature_records.append(feature_record)

        db.add_all(feature_records)

        db.commit()
        db.refresh(new_incident)

    except Exception as error:

        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=f"Failed to save incident and evidence: {str(error)}"
        )

    return {
        "prediction": "Anomaly",
        "anomaly_score": round(anomaly_score, 6),
        "status": "Potential incident detected",
        "incident": {
            "id": new_incident.id,
            "incident_id": new_incident.incident_id,
            "severity": new_incident.severity,
            "status": new_incident.status,
            "created_at": new_incident.created_at.isoformat(),
            "features_saved": len(feature_records)
        }
    }


# --------------------------------------------------
# 11. Retrieve all live incidents
# --------------------------------------------------

@app.get("/incidents")
def get_incidents(db: Session = Depends(get_db)):

    incidents = (
        db.query(models.Incident)
        .order_by(models.Incident.created_at.desc())
        .all()
    )

    return incidents


# --------------------------------------------------
# 12. Retrieve one live incident
# --------------------------------------------------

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


# --------------------------------------------------
# 13. Update incident status and record status history
# --------------------------------------------------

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

    if data.status == "resolved" and not data.resolution_notes:
        raise HTTPException(
            status_code=400,
            detail=(
                "Resolution notes are required "
                "before an incident can be resolved."
            )
        )

    previous_status = incident.status

    if previous_status == data.status:
        raise HTTPException(
            status_code=400,
            detail="Incident already has this status."
        )

    try:

        incident.status = data.status

        if data.status == "resolved":

            incident.resolution_notes = data.resolution_notes
            incident.resolved_at = datetime.now(timezone.utc)

        else:

            incident.resolution_notes = None
            incident.resolved_at = None

        history_record = models.IncidentStatusHistory(
            incident_id=incident.id,
            previous_status=previous_status,
            new_status=data.status,
            change_notes=(
                data.resolution_notes
                if data.status == "resolved"
                else None
            )
        )

        db.add(history_record)

        db.commit()
        db.refresh(incident)

    except Exception as error:

        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=(
                "Failed to update incident and history: "
                f"{str(error)}"
            )
        )

    return {
        "message": "Incident updated successfully",
        "incident_id": incident.incident_id,
        "previous_status": previous_status,
        "status": incident.status,
        "resolution_notes": incident.resolution_notes,
        "resolved_at": (
            incident.resolved_at.isoformat()
            if incident.resolved_at
            else None
        )
    }


# --------------------------------------------------
# 14. Retrieve incident status history
# --------------------------------------------------

@app.get("/incidents/{incident_db_id}/history")
def get_incident_status_history(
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

    history_records = (
        db.query(models.IncidentStatusHistory)
        .filter(
            models.IncidentStatusHistory.incident_id == incident_db_id
        )
        .order_by(
            models.IncidentStatusHistory.changed_at.asc()
        )
        .all()
    )

    return {
        "incident_id": incident.incident_id,
        "incident_db_id": incident.id,
        "total_changes": len(history_records),
        "history": [
            {
                "id": record.id,
                "previous_status": record.previous_status,
                "new_status": record.new_status,
                "change_notes": record.change_notes,
                "changed_at": record.changed_at.isoformat()
            }
            for record in history_records
        ]
    }


# --------------------------------------------------
# 15. Retrieve historical investigation features
# --------------------------------------------------

@app.get("/historical-investigations")
def get_historical_investigations(
    db: Session = Depends(get_db)
):

    records = (
        db.query(models.HistoricalInvestigationFeature)
        .filter(
            models.HistoricalInvestigationFeature
            .historical_incident_id == "INC-001"
        )
        .order_by(
            models.HistoricalInvestigationFeature
            .standardised_deviation.desc()
        )
        .all()
    )

    return [
        {
            "id": record.id,
            "historical_incident_id": record.historical_incident_id,
            "feature": record.feature,
            "training_mean": record.training_mean,
            "training_std": record.training_std,
            "incident_mean": record.incident_mean,
            "standardised_deviation": record.standardised_deviation,
            "incident_start": record.incident_start,
            "incident_end": record.incident_end,
            "incident_duration": record.incident_duration
        }
        for record in records
    ]


# --------------------------------------------------
# 16. Retrieve feature evidence for a live SMD incident
# --------------------------------------------------

@app.get("/incidents/{incident_db_id}/features")
def get_incident_features(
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

    if incident.incident_id.startswith("SYS-"):
        raise HTTPException(
            status_code=400,
            detail=(
                "This is a system-metrics incident. "
                "Use the system-metrics investigation endpoint."
            )
        )

    features = (
        db.query(models.IncidentFeature)
        .filter(
            models.IncidentFeature.incident_id == incident_db_id
        )
        .order_by(models.IncidentFeature.feature.asc())
        .all()
    )

    return {
        "incident_id": incident.incident_id,
        "features_count": len(features),
        "features": [
            {
                "feature": feature.feature,
                "feature_value": feature.feature_value,
                "original_smd_column": ORIGINAL_SMD_COLUMNS[feature.feature]
            }
            for feature in features
        ]
    }


# --------------------------------------------------
# 17. Investigate a live SMD incident
# --------------------------------------------------

@app.get("/incidents/{incident_db_id}/investigation")
def investigate_incident(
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

    if incident.incident_id.startswith("SYS-"):
        raise HTTPException(
            status_code=400,
            detail=(
                "This is a system-metrics incident. "
                "Use /system-metrics/incidents/"
                f"{incident_db_id}/investigation instead."
            )
        )

    features = (
        db.query(models.IncidentFeature)
        .filter(
            models.IncidentFeature.incident_id == incident_db_id
        )
        .order_by(models.IncidentFeature.feature.asc())
        .all()
    )

    if len(features) != EXPECTED_FEATURE_COUNT:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Expected {EXPECTED_FEATURE_COUNT} stored features, "
                f"but found {len(features)}."
            )
        )

    try:

        scaler = model.named_steps["scaler"]

        training_means = np.asarray(
            scaler.mean_,
            dtype=float
        )

        training_stds = np.asarray(
            scaler.scale_,
            dtype=float
        )

        if (
            len(training_means) != EXPECTED_FEATURE_COUNT
            or len(training_stds) != EXPECTED_FEATURE_COUNT
        ):
            raise ValueError(
                "Training statistics do not match the expected 30 features."
            )

        if (
            not np.all(np.isfinite(training_means))
            or not np.all(np.isfinite(training_stds))
        ):
            raise ValueError(
                "Training statistics contain invalid numerical values."
            )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve training statistics: {str(error)}"
        )

    investigation_results = []
    safeguarded_features = []

    for feature in features:

        feature_index = feature.feature

        if not 0 <= feature_index < EXPECTED_FEATURE_COUNT:
            raise HTTPException(
                status_code=500,
                detail=f"Invalid feature index: {feature_index}"
            )

        incident_value = float(feature.feature_value)
        training_mean = float(training_means[feature_index])
        training_std = float(training_stds[feature_index])

        safe_std = max(training_std, MIN_STD)

        if training_std < MIN_STD:
            safeguarded_features.append(feature_index)

        z_score = (
            incident_value - training_mean
        ) / safe_std

        if not np.isfinite(z_score):
            raise HTTPException(
                status_code=500,
                detail=f"Invalid Z-score for feature {feature_index}"
            )

        investigation_results.append({
            "feature_index": feature_index,
            "original_smd_column": ORIGINAL_SMD_COLUMNS[feature_index],
            "feature_value": round(incident_value, 6),
            "training_mean": round(training_mean, 6),
            "training_std": round(training_std, 6),
            "z_score": round(float(z_score), 6),
            "absolute_deviation": round(abs(float(z_score)), 6),
            "std_safeguarded": training_std < MIN_STD
        })

    investigation_results.sort(
        key=lambda item: item["absolute_deviation"],
        reverse=True
    )

    return {
        "incident_id": incident.incident_id,
        "incident_db_id": incident.id,
        "severity": incident.severity,
        "anomaly_score": round(incident.anomaly_score, 6),
        "features_analysed": len(investigation_results),
        "top_10_unusual_features": investigation_results[:10],
        "all_features": investigation_results,
        "safeguarded_features": safeguarded_features,
        "numerical_safeguard": {
            "minimum_standard_deviation": MIN_STD,
            "description": (
                "Standard deviations below the minimum safeguard "
                "are replaced by the minimum value for Z-score "
                "calculation. This prevents division by zero "
                "and extreme numerical instability."
            )
        },
        "investigation_note": (
            "Features are ranked by absolute Z-score against "
            "the training baseline. These are statistical deviations, "
            "not confirmed root causes. Feature indices refer to "
            "positions in the 30-feature model input. Original SMD "
            "column numbers are provided separately."
        )
    }


# --------------------------------------------------
# 18. Register System Metrics ML router
# --------------------------------------------------

app.include_router(system_metrics_router)

print("System Metrics ML router registered successfully!")
