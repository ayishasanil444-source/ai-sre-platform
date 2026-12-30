
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = PROJECT_ROOT / "OmniAnomaly-master" / "ServerMachineDataset"

FEATURE_CONFIG_PATH = (
    PROJECT_ROOT / "ml" / "smd_isolation_forest_calibrated.pkl"
)

MODEL_OUTPUT_DIR = PROJECT_ROOT / "ml" / "smd_pot_models"

THRESHOLD_OUTPUT_PATH = (
    PROJECT_ROOT / "ml" / "smd_pot_thresholds.json"
)

OMNIANOMALY_ROOT = PROJECT_ROOT / "OmniAnomaly-master"

if str(OMNIANOMALY_ROOT) not in sys.path:
    sys.path.insert(0, str(OMNIANOMALY_ROOT))

from omni_anomaly.spot import SPOT


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

TRAINING_RATIO = 0.70

POT_Q = 0.001
POT_LEVEL = 0.02

RANDOM_STATE = 42

N_ESTIMATORS = 100


# --------------------------------------------------
# LOAD FEATURE CONFIGURATION
# --------------------------------------------------

def load_feature_columns():
    if not FEATURE_CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Feature configuration not found: {FEATURE_CONFIG_PATH}"
        )

    bundle = joblib.load(FEATURE_CONFIG_PATH)

    feature_columns = bundle.get("feature_columns")

    if feature_columns is None:
        raise ValueError(
            "The calibrated model bundle has no feature_columns."
        )

    return list(feature_columns)


# --------------------------------------------------
# CALIBRATE ONE MACHINE
# --------------------------------------------------

def calibrate_machine(machine_id, feature_columns):

    train_path = DATA_ROOT / "train" / f"{machine_id}.txt"

    if not train_path.exists():
        raise FileNotFoundError(f"Training file not found: {train_path}")

    raw_data = np.loadtxt(train_path, delimiter=",")

    if raw_data.ndim != 2:
        raise ValueError("Unexpected training data dimensions.")

    if raw_data.shape[1] <= max(feature_columns):
        raise ValueError("Dataset does not contain the selected features.")

    data = raw_data[:, feature_columns]

    if data.shape[1] != 30:
        raise ValueError(
            f"Expected 30 selected features, received {data.shape[1]}."
        )

    split_index = int(len(data) * TRAINING_RATIO)

    training_data = data[:split_index]
    validation_data = data[split_index:]

    if len(training_data) < 100 or len(validation_data) < 100:
        raise ValueError("Insufficient training or validation observations.")

    # --------------------------------------------------
    # 1. TRAIN MACHINE-SPECIFIC ISOLATION FOREST
    # --------------------------------------------------

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        (
            "isolation_forest",
            IsolationForest(
                n_estimators=N_ESTIMATORS,
                contamination="auto",
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        )
    ])

    pipeline.fit(training_data)

    # --------------------------------------------------
    # 2. GENERATE VALIDATION SCORES
    # --------------------------------------------------

    validation_scores = pipeline.decision_function(validation_data)

    # Higher values mean more anomalous.
    validation_anomaly_scores = -validation_scores

    # --------------------------------------------------
    # 3. CALIBRATE POT THRESHOLD
    # --------------------------------------------------

    spot = SPOT(POT_Q)

    spot.fit(
        validation_scores,
        np.array([], dtype=float)
    )

    spot.initialize(
        level=POT_LEVEL,
        min_extrema=True,
        verbose=False
    )

    # min_extrema=True transforms scores into the
    # higher-is-more-anomalous direction.
    anomaly_threshold = float(spot.extreme_quantile)

    validation_alert_rate = float(
        np.mean(validation_anomaly_scores > anomaly_threshold) * 100
    )

    if not np.isfinite(anomaly_threshold):
        raise ValueError("POT produced an invalid threshold.")

    # --------------------------------------------------
    # 4. SAVE MODEL AND ITS MATCHING THRESHOLD TOGETHER
    # --------------------------------------------------

    MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_OUTPUT_DIR / f"{machine_id}.pkl"

    machine_bundle = {
        "machine_id": machine_id,
        "pipeline": pipeline,
        "anomaly_score_threshold": anomaly_threshold,
        "threshold_direction": "higher_score_more_anomalous",
        "feature_columns": feature_columns,
        "training_observations": len(training_data),
        "validation_observations": len(validation_data),
        "training_ratio": TRAINING_RATIO,
        "pot_q": POT_Q,
        "pot_level": POT_LEVEL,
        "random_state": RANDOM_STATE,
        "n_estimators": N_ESTIMATORS
    }

    joblib.dump(machine_bundle, model_path)

    return {
        "machine_id": machine_id,
        "model_path": str(model_path.relative_to(PROJECT_ROOT)),
        "anomaly_score_threshold": anomaly_threshold,
        "validation_alert_rate_percent": validation_alert_rate,
        "training_observations": len(training_data),
        "validation_observations": len(validation_data)
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\nSMD MACHINE-SPECIFIC POT MODEL CALIBRATION")
    print("=" * 65)

    feature_columns = load_feature_columns()

    machines = sorted(
        path.stem
        for path in (DATA_ROOT / "train").glob("machine-*.txt")
    )

    if not machines:
        raise FileNotFoundError("No SMD machine training files found.")

    print("Selected features:", len(feature_columns))
    print("Machines found:", len(machines))
    print("POT q:", POT_Q)
    print("POT level:", POT_LEVEL)

    MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    machine_results = {}
    skipped = []

    for machine_id in machines:

        print(f"\nCalibrating {machine_id}...")

        try:
            result = calibrate_machine(
                machine_id,
                feature_columns
            )

            machine_results[machine_id] = result

            print(
                "Anomaly threshold:",
                round(result["anomaly_score_threshold"], 6)
            )

            print(
                "Validation alert rate:",
                round(result["validation_alert_rate_percent"], 3),
                "%"
            )

            print("Saved model:", result["model_path"])

        except Exception as error:

            skipped.append({
                "machine_id": machine_id,
                "error": str(error)
            })

            print("SKIPPED:", error)

    # --------------------------------------------------
    # SAVE MACHINE INDEX
    # --------------------------------------------------

    threshold_data = {
        "threshold_direction": "higher_score_more_anomalous",
        "feature_columns": feature_columns,
        "training_ratio": TRAINING_RATIO,
        "pot_q": POT_Q,
        "pot_level": POT_LEVEL,
        "random_state": RANDOM_STATE,
        "machines": machine_results,
        "skipped": skipped
    }

    with open(THRESHOLD_OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(threshold_data, file, indent=4)

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("CALIBRATION SUMMARY")
    print("=" * 65)

    print("Successfully calibrated:", len(machine_results))
    print("Skipped:", len(skipped))
    print("Model directory:", MODEL_OUTPUT_DIR)
    print("Threshold index:", THRESHOLD_OUTPUT_PATH)

    if len(machine_results) != len(machines):
        print("\nWARNING: Some machines were not calibrated.")
    else:
        print("\nAll machine-specific models saved successfully.")


if __name__ == "__main__":
    main()
