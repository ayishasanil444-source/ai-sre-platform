import time

from backend.investigation_persistence import (
    persist_investigation_run,
)
from backend.prometheus_metrics import (
    setup_prometheus,
    record_incident_created,
    record_anomaly_observations,
    record_incident_status_transition,
    start_investigation,
    finish_investigation,
)
from backend.patchtst_api import router as patchtst_router
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone

import joblib
import numpy as np

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from backend.database import engine, Base, get_db, SessionLocal
from backend.metrics_recovery import restore_metrics_from_database
from backend import models
from backend.system_metrics import router as system_metrics_router
from backend.rag_context import retrieve_incident_context
from backend.smd_pot import predict_anomalies, load_smd_model
from backend.llm_rca import generate_llm_rca
from backend.investigation_graph import run_investigation_graph


# --------------------------------------------------
# 1. DATABASE INITIALIZATION
# --------------------------------------------------

Base.metadata.create_all(bind=engine)


# --------------------------------------------------
# 2. FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="AI SRE Incident Detection Platform",
    description="AI-powered infrastructure anomaly detection and incident investigation API",
    version="2.0.0"
)

setup_prometheus(app)
@app.on_event("startup")
def restore_persistent_prometheus_metrics():

    db = SessionLocal()

    try:
        restored_metrics = restore_metrics_from_database(db)

        print(
            "Prometheus metrics restored from database:",
            restored_metrics,
        )

    finally:
        db.close()
# --------------------------------------------------
# 3. CORS CONFIGURATION
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:8080",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# 4. LOAD ORIGINAL SMD MACHINE LEARNING MODEL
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
# 5. ORIGINAL SMD FEATURE-COLUMN MAPPING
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
# 6. SEVERITY CLASSIFICATION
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
# 7. REQUEST VALIDATION MODELS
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
# 8. HOME ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Welcome to AI SRE Incident Detection Platform",
        "status": "Running",
        "version": "2.0.0"
    }


# --------------------------------------------------
# 9. HEALTH ENDPOINT
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "Healthy",
        "model_loaded": model is not None
    }


# --------------------------------------------------
# 10. ORIGINAL SMD ANOMALY PREDICTION ENDPOINT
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

        record_incident_created(
            source="smd_isolation_forest",
            severity=new_incident.severity
        )

        record_anomaly_observations(
            source="smd_isolation_forest",
            count=1
        )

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
# 11. RETRIEVE ALL LIVE INCIDENTS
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
# 12. RETRIEVE ONE LIVE INCIDENT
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
# 13. UPDATE INCIDENT STATUS AND RECORD STATUS HISTORY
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

        record_incident_status_transition(
            previous_status=previous_status,
            new_status=incident.status
        )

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
# 14. RETRIEVE INCIDENT STATUS HISTORY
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
# 15. RETRIEVE HISTORICAL INVESTIGATION FEATURES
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
# 16. RETRIEVE FEATURE EVIDENCE FOR A LIVE SMD INCIDENT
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
# 17. INVESTIGATE A LIVE SMD INCIDENT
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

        # POT incidents must use the scaler from the same
        # machine-specific model that generated their anomaly score.
        # Legacy incidents without machine_id use the original SMD scaler.
        if incident.machine_id:
            model_bundle = load_smd_model(incident.machine_id)
            investigation_model = model_bundle["pipeline"]
            baseline_source = f"machine_specific_pot:{incident.machine_id}"
        else:
            investigation_model = model
            baseline_source = "legacy_smd_isolation_forest"

        scaler = investigation_model.named_steps["scaler"]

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
            "smd_dimension": ORIGINAL_SMD_COLUMNS[feature_index] + 1,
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

    # --------------------------------------------------
    # 18. RAG CONTEXT RETRIEVAL
    # --------------------------------------------------

    # SMD feature indices do not have descriptive metric names.
    # Include the feature index, original column, observed value
    # and Z-score to provide evidence for semantic retrieval.

    query_parts = [
        "Server Machine Dataset infrastructure anomaly investigation",
        f"Incident ID: {incident.incident_id}",
        f"Severity: {incident.severity}",
        f"Anomaly score: {incident.anomaly_score}",
        "Historical server monitoring incident and troubleshooting"
    ]

    # Include the ten most unusual feature observations.
    for feature in investigation_results[:10]:

        query_parts.append(
            f"Feature index: {feature['feature_index']}, "
            f"original SMD column: {feature['original_smd_column']}, "
            f"SMD dimension: {feature['smd_dimension']}, "
            f"observed value: {feature['feature_value']}, "
            f"Z-score: {feature['z_score']}"
        )

    rag_query = ". ".join(query_parts)

    # Retrieve similar incidents and runbooks.
    # RAG errors must not interrupt the statistical investigation.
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
    # 19. FINAL INVESTIGATION RESPONSE
    # --------------------------------------------------

    return {
        "incident_id": incident.incident_id,
        "incident_db_id": incident.id,
        "severity": incident.severity,
        "anomaly_score": round(incident.anomaly_score, 6),
        "features_analysed": len(investigation_results),
        "training_baseline_source": baseline_source,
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
        "rag_context": rag_context,
        "investigation_note": (
            "Features are ranked by absolute Z-score against "
            "the correct training baseline for this incident. "
            "Machine-specific POT incidents use their own machine "
            "training scaler; legacy incidents use the original SMD "
            "scaler. These are statistical deviations, "
            "not confirmed root causes. Feature indices refer to "
            "positions in the 30-feature model input. Original SMD "
            "column numbers and one-based SMD dimension identifiers "
            "are provided separately. Historical "
            "incidents and troubleshooting runbooks are retrieved "
            "using semantic similarity. Retrieved records provide "
            "supporting context and do not confirm the actual root "
            "cause."
        )
    }


# --------------------------------------------------
# 20. GENERATE LLM-POWERED ROOT-CAUSE ANALYSIS
# --------------------------------------------------

@app.post("/incidents/{incident_db_id}/rca")
def generate_incident_rca(
    incident_db_id: int,
    db: Session = Depends(get_db)
):
    """
    Generate an evidence-grounded RCA report for a saved SMD incident.

    This endpoint reuses the existing statistical investigation and RAG
    retrieval before asking the LLM to produce hypotheses and safe checks.
    It does not execute remediation actions.
    """

    # Reuse the existing investigation function directly.
    # This avoids making an unnecessary HTTP request back to this API.
    investigation = investigate_incident(
        incident_db_id=incident_db_id,
        db=db
    )

    try:
        return generate_llm_rca(investigation)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except RuntimeError as error:
        raise HTTPException(
            status_code=502,
            detail=str(error)
        )


# --------------------------------------------------


# --------------------------------------------------
# LANGGRAPH MULTI-STEP INCIDENT INVESTIGATION
# --------------------------------------------------


@app.post("/incidents/{incident_db_id}/investigation-graph")
def investigate_incident_with_graph(
    incident_db_id: int,
    db: Session = Depends(get_db),
):
    """
    Run the multi-step LangGraph investigation workflow.

    Automatically selects the correct existing investigation
    function for SMD or System Metrics incidents.

    Persists both successful and failed investigation runs.
    Does not execute remediation actions.
    """

    incident = (
        db.query(models.Incident)
        .filter(models.Incident.id == incident_db_id)
        .first()
    )

    if incident is None:
        raise HTTPException(
            status_code=404,
            detail="Incident not found.",
        )

    if incident.incident_id.startswith("SYS-"):
        from backend.system_metrics import (
            investigate_system_metrics_incident,
        )
        investigation_loader = investigate_system_metrics_incident
    else:
        investigation_loader = investigate_incident

    investigation_start = start_investigation()
    investigation_outcome = "failure"
    investigation_error = None

    try:
        result = run_investigation_graph(
            incident_db_id=incident_db_id,
            db=db,
            investigation_loader=investigation_loader,
        )

        if result.get("status") != "success":

            if isinstance(result.get("error"), str):
                investigation_error = result["error"]
            else:
                investigation_error = str(result)

            raise HTTPException(
                status_code=502,
                detail=result,
            )

        investigation_outcome = "success"

        return result

    except HTTPException as error:

        if investigation_error is None:
            investigation_error = str(error.detail)

        raise

    except Exception as error:

        investigation_error = str(error)

        raise HTTPException(
            status_code=500,
            detail=f"LangGraph investigation failed: {error}",
        )

    finally:

        duration_seconds = (
            time.perf_counter() - investigation_start
        )

        try:
            persist_investigation_run(
                db=db,
                incident_db_id=incident_db_id,
                outcome=investigation_outcome,
                duration_seconds=duration_seconds,
                error_message=investigation_error,
            )

        except Exception as persistence_error:
            print(
                "Failed to persist investigation run:",
                str(persistence_error),
            )

        finally:
            finish_investigation(
                start_time=investigation_start,
                outcome=investigation_outcome,
            )


# 21. SMD MACHINE-SPECIFIC POT PREDICTION
# --------------------------------------------------

class SMDPOTPredictionRequest(BaseModel):

    machine_id: str = Field(
        ...,
        min_length=1,
        max_length=32,
        description="SMD machine identifier, e.g. machine-1-1"
    )

    features: list[list[float]] = Field(
        ...,
        min_length=1,
        description="One or more observations, each containing exactly 30 values"
    )

    @field_validator("features")
    @classmethod
    def validate_smd_pot_features(cls, values):

        for row in values:
            if len(row) != EXPECTED_FEATURE_COUNT:
                raise ValueError(
                    f"Each observation must contain exactly {EXPECTED_FEATURE_COUNT} features."
                )

            if not all(np.isfinite(value) for value in row):
                raise ValueError("Feature values must be finite numbers.")

        return values


def classify_pot_severity(anomaly_score: float, pot_threshold: float) -> str:
    """Assign a provisional severity using the score-to-threshold ratio.

    These ratios are initial operational heuristics, not clinically or
    statistically validated severity boundaries. They can be tuned later
    using incident outcomes and operator feedback.
    """
    if pot_threshold <= 0:
        return "medium"

    exceedance_ratio = anomaly_score / pot_threshold

    if exceedance_ratio >= 2.0:
        return "critical"
    if exceedance_ratio >= 1.5:
        return "high"
    if exceedance_ratio >= 1.1:
        return "medium"
    return "low"


# Consecutive anomaly observations separated by at most this many normal
# observations are grouped into one incident event. Keep this configurable.
SMD_EVENT_GAP_TOLERANCE = 5


def group_anomaly_events(predictions, gap_tolerance=SMD_EVENT_GAP_TOLERANCE):
    """Group nearby anomaly observations into incident events.

    Every anomaly remains represented in smd_observations. Grouping only
    controls how many Incident records are created.
    """
    anomaly_predictions = [
        item for item in predictions if item["is_anomaly"]
    ]
    anomaly_predictions.sort(key=lambda item: item["observation_index"])

    events = []
    for prediction in anomaly_predictions:
        index = int(prediction["observation_index"])
        if (
            not events
            or index - events[-1]["observations"][-1]["observation_index"]
            > gap_tolerance + 1
        ):
            events.append({"observations": [prediction]})
        else:
            events[-1]["observations"].append(prediction)

    return events


@app.post("/predict-smd-pot")
def predict_smd_pot(
    data: SMDPOTPredictionRequest,
    db: Session = Depends(get_db)
):
    """Analyse one complete machine test dataset and persist its observations.

    Each request receives a unique dataset_id. Observation indices refer to
    row positions in the submitted dataset and start at zero. Nearby anomaly
    observations are grouped into incident events; every observation is kept.
    """

    try:
        predictions = predict_anomalies(
            machine_id=data.machine_id,
            features=data.features
        )

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error))

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"SMD POT prediction failed: {str(error)}"
        )

    if len(predictions) != len(data.features):
        raise HTTPException(
            status_code=500,
            detail=(
                "Prediction count does not match the number of submitted "
                "observations. No data was saved."
            )
        )

    dataset_id = uuid4().hex
    saved_incidents = []
    observation_records = []

    # Build incident events before writing anything to the database.
    anomaly_events = group_anomaly_events(predictions)
    incident_by_observation_index = {}

    try:
        for event_number, event in enumerate(anomaly_events, start=1):
            event_predictions = event["observations"]

            # Use the highest-scoring observation as the representative
            # evidence vector for the incident's initial RCA investigation.
            peak_prediction = max(
                event_predictions,
                key=lambda item: item["anomaly_score"]
            )
            peak_index = int(peak_prediction["observation_index"])
            peak_features = data.features[peak_index]
            peak_score = float(peak_prediction["anomaly_score"])
            pot_threshold = float(peak_prediction["pot_threshold"])

            incident = models.Incident(
                incident_id=(
                    f"SMD-{data.machine_id}-{uuid4().hex[:8].upper()}"
                ),
                anomaly_score=peak_score,
                severity=classify_pot_severity(peak_score, pot_threshold),
                status="open",
                machine_id=data.machine_id
            )
            db.add(incident)
            db.flush()

            feature_records = [
                models.IncidentFeature(
                    incident_id=incident.id,
                    feature=feature_index,
                    feature_value=float(feature_value)
                )
                for feature_index, feature_value in enumerate(peak_features)
            ]
            db.add_all(feature_records)

            event_indices = [
                int(item["observation_index"]) for item in event_predictions
            ]
            for index in event_indices:
                incident_by_observation_index[index] = incident.id

            saved_incidents.append({
                "database_id": incident.id,
                "incident_id": incident.incident_id,
                "machine_id": incident.machine_id,
                "event_number": event_number,
                "event_start_index": min(event_indices),
                "event_end_index": max(event_indices),
                "anomalous_observations": len(event_indices),
                "peak_observation_index": peak_index,
                "anomaly_score": peak_score,
                "severity": incident.severity,
                "status": incident.status,
                "features_saved": len(feature_records)
            })

        # Persist every observation, including normal rows. Each anomalous
        # row points to its grouped incident event; normal rows have no link.
        for prediction in predictions:
            observation_index = int(prediction["observation_index"])
            if not 0 <= observation_index < len(data.features):
                raise ValueError(
                    f"Invalid observation index: {observation_index}"
                )

            feature_values = data.features[observation_index]
            is_anomaly = bool(prediction["is_anomaly"])

            observation_records.append(
                models.SMDObservation(
                    dataset_id=dataset_id,
                    machine_id=data.machine_id,
                    observation_index=observation_index,
                    features=[float(value) for value in feature_values],
                    anomaly_score=float(prediction["anomaly_score"]),
                    pot_threshold=float(prediction["pot_threshold"]),
                    is_anomaly=1 if is_anomaly else 0,
                    incident_db_id=(
                        incident_by_observation_index.get(observation_index)
                        if is_anomaly else None
                    )
                )
            )

        db.add_all(observation_records)
        db.commit()

        for saved_incident in saved_incidents:
            record_incident_created(
                source="smd_pot",
                severity=saved_incident["severity"]
            )

        record_anomaly_observations(
            source="smd_pot",
            count=sum(1 for item in predictions if item["is_anomaly"])
        )

    except Exception as error:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail=f"Failed to save SMD observations and incidents: {str(error)}"
        )

    anomaly_count = sum(1 for item in predictions if item["is_anomaly"])

    return {
        "dataset_id": dataset_id,
        "machine_id": data.machine_id,
        "observations_analysed": len(predictions),
        "observations_saved": len(observation_records),
        "anomalies_detected": anomaly_count,
        "normal_observations": len(predictions) - anomaly_count,
        "incident_events_created": len(saved_incidents),
        "event_gap_tolerance": SMD_EVENT_GAP_TOLERANCE,
        "saved_incidents": saved_incidents,
        "predictions": predictions
    }


# --------------------------------------------------
# 22. RETRIEVE SMD INCIDENT OBSERVATION TIMELINE
# --------------------------------------------------

@app.get("/incidents/{incident_db_id}/timeline")
def get_incident_timeline(
    incident_db_id: int,
    window: int = 50,
    feature_index: int = 0,
    db: Session = Depends(get_db)
):
    """Return observations around a persisted SMD incident event.

    The event boundaries are derived from linked anomalous observations.
    Normal observations between/around the event are included for context.
    """
    if not 1 <= window <= 500:
        raise HTTPException(
            status_code=400,
            detail="window must be between 1 and 500 observations."
        )

    if not 0 <= feature_index < EXPECTED_FEATURE_COUNT:
        raise HTTPException(
            status_code=400,
            detail=f"feature_index must be between 0 and {EXPECTED_FEATURE_COUNT - 1}."
        )

    incident = (
        db.query(models.Incident)
        .filter(models.Incident.id == incident_db_id)
        .first()
    )
    if incident is None:
        raise HTTPException(status_code=404, detail="Incident not found.")

    if incident.incident_id.startswith("SYS-"):
        raise HTTPException(
            status_code=400,
            detail="Timeline endpoint currently supports SMD incidents only."
        )

    linked_observations = (
        db.query(models.SMDObservation)
        .filter(models.SMDObservation.incident_db_id == incident_db_id)
        .order_by(models.SMDObservation.observation_index.asc())
        .all()
    )
    if not linked_observations:
        raise HTTPException(
            status_code=404,
            detail=(
                "No persisted SMD observation history is linked to this incident. "
                "This may be a legacy incident created before observation history was enabled."
            )
        )

    dataset_ids = {row.dataset_id for row in linked_observations}
    machine_ids = {row.machine_id for row in linked_observations}
    if len(dataset_ids) != 1 or len(machine_ids) != 1:
        raise HTTPException(
            status_code=500,
            detail="Incident observation links contain inconsistent dataset or machine identifiers."
        )

    dataset_id = next(iter(dataset_ids))
    machine_id = next(iter(machine_ids))
    event_start = min(row.observation_index for row in linked_observations)
    event_end = max(row.observation_index for row in linked_observations)
    peak_observation = max(linked_observations, key=lambda row: row.anomaly_score)

    range_start = max(0, event_start - window)
    range_end = event_end + window
    timeline_rows = (
        db.query(models.SMDObservation)
        .filter(
            models.SMDObservation.dataset_id == dataset_id,
            models.SMDObservation.machine_id == machine_id,
            models.SMDObservation.observation_index >= range_start,
            models.SMDObservation.observation_index <= range_end
        )
        .order_by(models.SMDObservation.observation_index.asc())
        .all()
    )

    points = []
    for row in timeline_rows:
        feature_values = row.features
        if not isinstance(feature_values, list) or len(feature_values) != EXPECTED_FEATURE_COUNT:
            raise HTTPException(
                status_code=500,
                detail=(
                    f"Observation {row.observation_index} has invalid stored feature data."
                )
            )
        points.append({
            "observation_index": row.observation_index,
            "feature_value": float(feature_values[feature_index]),
            "anomaly_score": float(row.anomaly_score),
            "pot_threshold": float(row.pot_threshold),
            "is_anomaly": bool(row.is_anomaly),
            "incident_db_id": row.incident_db_id
        })

    return {
        "incident_db_id": incident.id,
        "incident_id": incident.incident_id,
        "dataset_id": dataset_id,
        "machine_id": machine_id,
        "event_start_index": event_start,
        "event_end_index": event_end,
        "peak_observation_index": peak_observation.observation_index,
        "anomalous_observations": len(linked_observations),
        "window_before_after": window,
        "selected_feature_index": feature_index,
        "selected_original_smd_column": ORIGINAL_SMD_COLUMNS[feature_index],
        "observations_returned": len(points),
        "timeline": points
    }


# --------------------------------------------------
# 23. REGISTER SYSTEM METRICS ML ROUTER
# --------------------------------------------------

app.include_router(system_metrics_router)

print("System Metrics ML router registered successfully!")
# --------------------------------------------------
# 24. REGISTER PATCHTST EXPERIMENTAL ML ROUTER
# --------------------------------------------------

app.include_router(patchtst_router)

print("PatchTST experimental ML router registered successfully!")
