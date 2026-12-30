
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from backend import models
from backend.database import get_db
from backend.prometheus_metrics import record_incident_created
from backend.rca import (
    generate_root_cause_hypotheses,
    generate_hypothesis_summary,
)
from backend.rag_context import retrieve_incident_context


# --------------------------------------------------
# 1. API ROUTER
# --------------------------------------------------

router = APIRouter(
    tags=["System Metrics Anomaly Detection"]
)


# --------------------------------------------------
# 2. LOAD SYSTEM METRICS MODEL
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "ml"
    / "system_metrics_isolation_forest.pkl"
)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"System metrics model not found: {MODEL_PATH}"
    )

model_bundle = joblib.load(MODEL_PATH)

system_model = model_bundle["model"]

FEATURE_COLUMNS = model_bundle["feature_columns"]

TRAINING_MEANS = model_bundle["training_means"]

TRAINING_STDS = model_bundle["training_stds"]

EXPECTED_FEATURE_COUNT = 8

MIN_STD = 1e-8

if len(FEATURE_COLUMNS) != EXPECTED_FEATURE_COUNT:
    raise ValueError("System metrics model must contain 8 features.")

if (
    set(TRAINING_MEANS) != set(FEATURE_COLUMNS)
    or set(TRAINING_STDS) != set(FEATURE_COLUMNS)
):
    raise ValueError(
        "Training statistics do not match model feature columns."
    )

print("System metrics Isolation Forest loaded successfully!")


# --------------------------------------------------
# 3. REQUEST VALIDATION
# --------------------------------------------------

class SystemMetricsPredictionRequest(BaseModel):

    features: list[float] = Field(
        ...,
        min_length=8,
        max_length=8,
        description="Exactly 8 system monitoring features"
    )

    @field_validator("features")
    @classmethod
    def validate_features(cls, values):

        if not all(np.isfinite(value) for value in values):
            raise ValueError(
                "Feature values must be finite numbers."
            )

        return values


# --------------------------------------------------
# 4. SYSTEM METRICS PREDICTION ENDPOINT
# --------------------------------------------------

@router.post("/predict-system-metrics")
def predict_system_metrics(
    request: SystemMetricsPredictionRequest,
    db: Session = Depends(get_db)
):

    try:

        # Convert incoming values into a DataFrame.
        input_data = pd.DataFrame(
            [request.features],
            columns=FEATURE_COLUMNS
        )

        # Predict normal behaviour or anomaly.
        prediction = int(system_model.predict(input_data)[0])

        # Calculate anomaly score.
        anomaly_score = float(
            system_model.decision_function(input_data)[0]
        )

        # Normal observation: do not create an incident.
        if prediction == 1:

            return {
                "status": "normal",
                "prediction": 1,
                "anomaly_score": round(anomaly_score, 6),
                "incident_created": False,
                "message": "System metrics are within the model's normal classification."
            }

        # Anomaly detected.
        # Severity remains provisional until calibrated
        # against labelled incident data.
        incident_id = f"SYS-{uuid4().hex[:8].upper()}"

        incident = models.Incident(
            incident_id=incident_id,
            anomaly_score=anomaly_score,
            severity="low",
            status="open"
        )

        db.add(incident)

        # Obtain the database-generated incident ID.
        db.flush()

        # Save all 8 feature values.
        for index, feature_value in enumerate(request.features):

            db.add(
                models.IncidentFeature(
                    incident_id=incident.id,
                    feature=index,
                    feature_value=feature_value
                )
            )

        db.commit()
        db.refresh(incident)
        record_incident_created(
            source="system_metrics",
            severity=incident.severity
        )

        return {
            "status": "anomaly",
            "prediction": -1,
            "anomaly_score": round(anomaly_score, 6),
            "incident_created": True,
            "incident_db_id": incident.id,
            "incident_id": incident.incident_id,
            "severity": incident.severity,
            "message": "System anomaly detected and incident saved."
        }

    except Exception as error:

        db.rollback()

        if isinstance(error, HTTPException):
            raise

        raise HTTPException(
            status_code=500,
            detail=f"System metrics prediction failed: {str(error)}"
        )


# --------------------------------------------------
# 5. SYSTEM METRICS INVESTIGATION ENDPOINT
# --------------------------------------------------

@router.get(
    "/system-metrics/incidents/{incident_db_id}/investigation"
)
def investigate_system_metrics_incident(
    incident_db_id: int,
    db: Session = Depends(get_db)
):

    # Find incident.
    incident = (
        db.query(models.Incident)
        .filter(models.Incident.id == incident_db_id)
        .first()
    )

    if incident is None:

        raise HTTPException(
            status_code=404,
            detail="Incident not found."
        )

    # Only investigate incidents created by this model.
    if not incident.incident_id.startswith("SYS-"):

        raise HTTPException(
            status_code=400,
            detail="This is not a system metrics incident."
        )

    # Retrieve stored feature values.
    features = (
        db.query(models.IncidentFeature)
        .filter(
            models.IncidentFeature.incident_id == incident.id
        )
        .order_by(models.IncidentFeature.feature.asc())
        .all()
    )

    if len(features) != EXPECTED_FEATURE_COUNT:

        raise HTTPException(
            status_code=400,
            detail="Expected exactly 8 stored system metrics features."
        )

    investigation_results = []

    safeguarded_features = []

    # Compare incident values against training baseline.
    for feature in features:

        feature_index = feature.feature

        if not 0 <= feature_index < EXPECTED_FEATURE_COUNT:

            raise HTTPException(
                status_code=500,
                detail=f"Invalid feature index: {feature_index}"
            )

        feature_name = FEATURE_COLUMNS[feature_index]

        observed_value = float(feature.feature_value)

        training_mean = float(
            TRAINING_MEANS[feature_name]
        )

        training_std = float(
            TRAINING_STDS[feature_name]
        )

        safe_std = max(training_std, MIN_STD)

        if training_std < MIN_STD:
            safeguarded_features.append(feature_name)

        z_score = (
            observed_value - training_mean
        ) / safe_std

        if not np.isfinite(z_score):

            raise HTTPException(
                status_code=500,
                detail=f"Invalid Z-score for {feature_name}"
            )

        investigation_results.append({

            "feature_index": feature_index,

            "feature_name": feature_name,

            "feature_value": round(observed_value, 6),

            "training_mean": round(training_mean, 6),

            "training_std": round(training_std, 6),

            "z_score": round(float(z_score), 6),

            "absolute_deviation": round(
                abs(float(z_score)), 6
            ),

            "indicator": (
                "Unusual"
                if abs(z_score) >= 2
                else "Within expected range"
            ),

            "std_safeguarded": training_std < MIN_STD

        })

    # Rank features by absolute Z-score.
    investigation_results.sort(
        key=lambda item: item["absolute_deviation"],
        reverse=True
    )

    unusual_features = [
        item
        for item in investigation_results
        if item["indicator"] == "Unusual"
    ]

    # --------------------------------------------------
    # 6. ROOT CAUSE HYPOTHESIS GENERATION
    # --------------------------------------------------

    # Generate possible root causes using unusual
    # System Metrics features and their Z-scores.
    root_cause_hypotheses = generate_root_cause_hypotheses(
        unusual_features
    )

    # Generate a summary of the hypotheses.
    hypothesis_summary = generate_hypothesis_summary(
        root_cause_hypotheses
    )

    # --------------------------------------------------
    # 7. RAG CONTEXT RETRIEVAL
    # --------------------------------------------------

    # Build a semantic search query using the incident
    # details and the most unusual system metrics.

    query_parts = [
        "System metrics anomaly investigation",
        f"Incident ID: {incident.incident_id}",
        f"Severity: {incident.severity}",
        f"Anomaly score: {incident.anomaly_score}"
    ]

    # Include the five most unusual features.
    for feature in investigation_results[:5]:

        query_parts.append(
            f"Metric: {feature['feature_name']}, "
            f"observed value: {feature['feature_value']}, "
            f"Z-score: {feature['z_score']}, "
            f"indicator: {feature['indicator']}"
        )

    rag_query = ". ".join(query_parts)

    # Retrieve similar incidents and troubleshooting runbooks.
    # The investigation continues even if retrieval fails.
    try:

        rag_context = retrieve_incident_context(
            query=rag_query,
            incident_limit=3,
            runbook_limit=3
        )

    except Exception as error:

        rag_context = {
            "status": "unavailable",
            "query": rag_query,
            "similar_incidents": [],
            "recommended_runbooks": [],
            "retrieval_errors": [
                {
                    "source": "rag_context",
                    "message": str(error)
                }
            ]
        }

    # --------------------------------------------------
    # 8. FINAL INVESTIGATION RESPONSE
    # --------------------------------------------------

    return {

        "incident_id": incident.incident_id,

        "incident_db_id": incident.id,

        "severity": incident.severity,

        "anomaly_score": round(
            incident.anomaly_score, 6
        ),

        "features_analysed": len(investigation_results),

        "top_10_unusual_features": investigation_results[:10],

        "unusual_features": unusual_features,

        "all_features": investigation_results,

        "safeguarded_features": safeguarded_features,

        "root_cause_hypotheses": root_cause_hypotheses,

        "hypothesis_summary": hypothesis_summary,

        "rag_context": rag_context,

        "investigation_note": (
            "Features are ranked by absolute Z-score against "
            "the Isolation Forest training baseline. A Z-score "
            "threshold of 2 is used as a statistical indicator. "
            "Root-cause hypotheses are generated using "
            "named feature combinations. They are possible "
            "explanations and are not confirmed root causes. "
            "Historical incidents and troubleshooting runbooks "
            "are retrieved using semantic similarity. Retrieved "
            "records provide supporting context and do not "
            "confirm the actual root cause. Further investigation "
            "is required to validate all hypotheses."
        )

    }
