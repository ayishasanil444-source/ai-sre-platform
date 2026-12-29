
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIRECTORY = PROJECT_ROOT / "ml" / "smd_pot_models"

EXPECTED_FEATURE_COUNT = 30

MACHINE_ID_PATTERN = re.compile(r"^machine-\d+-\d+$")


# --------------------------------------------------
# VALIDATE MACHINE ID
# --------------------------------------------------

def validate_machine_id(machine_id: str) -> str:

    if not isinstance(machine_id, str):
        raise ValueError("Machine ID must be a string.")

    if not MACHINE_ID_PATTERN.fullmatch(machine_id):
        raise ValueError(
            "Invalid machine ID. Expected format: machine-1-1."
        )

    return machine_id


# --------------------------------------------------
# LOAD MACHINE-SPECIFIC MODEL
# --------------------------------------------------

def load_smd_model(machine_id: str) -> dict[str, Any]:

    machine_id = validate_machine_id(machine_id)

    model_path = MODEL_DIRECTORY / f"{machine_id}.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            f"No calibrated POT model found for {machine_id}."
        )

    model_bundle = joblib.load(model_path)

    if model_bundle.get("machine_id") != machine_id:
        raise ValueError(
            "Loaded model machine ID does not match the requested machine."
        )

    pipeline = model_bundle.get("pipeline")

    if pipeline is None:
        raise ValueError("Model bundle does not contain a pipeline.")

    if pipeline.n_features_in_ != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} model features, "
            f"received {pipeline.n_features_in_}."
        )

    threshold = model_bundle.get("anomaly_score_threshold")

    if threshold is None or not np.isfinite(threshold):
        raise ValueError("Invalid POT anomaly threshold.")

    if (
        model_bundle.get("threshold_direction")
        != "higher_score_more_anomalous"
    ):
        raise ValueError("Unsupported POT threshold direction.")

    return model_bundle


# --------------------------------------------------
# VALIDATE INPUT FEATURES
# --------------------------------------------------

def validate_features(features: Any) -> np.ndarray:

    data = np.asarray(features, dtype=float)

    if data.ndim == 1:
        data = data.reshape(1, -1)

    if data.ndim != 2:
        raise ValueError(
            "Features must be a one-dimensional or two-dimensional array."
        )

    if data.shape[1] != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} features, "
            f"received {data.shape[1]}."
        )

    if data.shape[0] == 0:
        raise ValueError("At least one observation is required.")

    if not np.isfinite(data).all():
        raise ValueError("Features contain NaN or infinite values.")

    return data


# --------------------------------------------------
# CALCULATE ANOMALY SCORES
# --------------------------------------------------

def calculate_anomaly_scores(
    features: Any,
    model_bundle: dict[str, Any]
) -> np.ndarray:

    data = validate_features(features)

    pipeline = model_bundle["pipeline"]

    # Isolation Forest gives lower decision scores
    # to more anomalous observations.
    # Negating the score makes higher values anomalous.
    anomaly_scores = -pipeline.decision_function(data)

    return np.asarray(anomaly_scores, dtype=float)


# --------------------------------------------------
# PREDICT ANOMALIES USING MACHINE-SPECIFIC POT
# --------------------------------------------------

def predict_anomalies(
    machine_id: str,
    features: Any
) -> list[dict[str, Any]]:

    machine_id = validate_machine_id(machine_id)

    # Load the model and its matching threshold.
    model_bundle = load_smd_model(machine_id)

    anomaly_scores = calculate_anomaly_scores(
        features,
        model_bundle
    )

    threshold = float(
        model_bundle["anomaly_score_threshold"]
    )

    predictions = []

    for index, score in enumerate(anomaly_scores):

        is_anomaly = bool(score > threshold)

        predictions.append({
            "machine_id": machine_id,
            "observation_index": index,
            "anomaly_score": float(score),
            "pot_threshold": threshold,
            "is_anomaly": is_anomaly,
            "status": "anomaly" if is_anomaly else "normal"
        })

    return predictions
