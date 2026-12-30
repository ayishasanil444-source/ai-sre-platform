
from pathlib import Path

import joblib
import numpy as np

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ==================================================
# 1. PATHS AND CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    BASE_DIR
    / "OmniAnomaly-master"
    / "ServerMachineDataset"
)

TRAIN_PATH = DATASET_DIR / "train" / "machine-1-1.txt"
TEST_PATH = DATASET_DIR / "test" / "machine-1-1.txt"
LABEL_PATH = DATASET_DIR / "test_label" / "machine-1-1.txt"

EXISTING_MODEL_PATH = (
    BASE_DIR / "ml" / "isolation_forest_pipeline.pkl"
)

NEW_MODEL_PATH = (
    BASE_DIR / "ml" / "smd_isolation_forest_calibrated.pkl"
)

FEATURE_COLUMNS = [
    0, 1, 2, 3, 5, 6, 8, 9,
    10, 11, 12, 13, 14, 15,
    18, 19, 20, 21, 22, 23,
    24, 25, 27, 29, 30, 31,
    32, 33, 34, 35
]

TRAIN_RATIO = 0.70
CALIBRATION_QUANTILE = 0.95


# ==================================================
# 2. LOAD DATA
# ==================================================

print("\nLoading SMD dataset...")

train_data = np.loadtxt(
    TRAIN_PATH,
    delimiter=","
)[:, FEATURE_COLUMNS]

test_data = np.loadtxt(
    TEST_PATH,
    delimiter=","
)[:, FEATURE_COLUMNS]

test_labels = np.loadtxt(
    LABEL_PATH,
    delimiter=","
).astype(int)

print("Training data:", train_data.shape)
print("Test data:", test_data.shape)
print("Test labels:", test_labels.shape)


# ==================================================
# 3. CHRONOLOGICAL SPLIT
# ==================================================

print("\nCreating chronological split...")

split_index = int(len(train_data) * TRAIN_RATIO)

training_data = train_data[:split_index]
validation_data = train_data[split_index:]

print("Training observations:", len(training_data))
print("Validation observations:", len(validation_data))


# ==================================================
# 4. TRAIN NEW ISOLATION FOREST
# ==================================================

print("\nTraining new Isolation Forest...")

new_model = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        (
            "model",
            IsolationForest(
                n_estimators=100,
                contamination="auto",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)

new_model.fit(training_data)

print("Model training completed.")


# ==================================================
# 5. CALIBRATE THRESHOLD
# ==================================================

print("\nCalibrating threshold...")

validation_scores = -new_model.decision_function(
    validation_data
)

anomaly_threshold = float(
    np.quantile(
        validation_scores,
        CALIBRATION_QUANTILE
    )
)

validation_predictions = (
    validation_scores >= anomaly_threshold
).astype(int)

print("Calibration percentile:", CALIBRATION_QUANTILE)
print("Anomaly threshold:", anomaly_threshold)

print(
    "Validation alert percentage:",
    round(validation_predictions.mean() * 100, 2),
    "%"
)


# ==================================================
# 6. EVALUATION FUNCTION
# ==================================================

def evaluate_model(name, labels, predictions, scores):

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            labels,
            predictions,
            labels=[0, 1]
        )
    )

    print("\nClassification Report:")

    print(
        classification_report(
            labels,
            predictions,
            target_names=["Normal", "Anomaly"],
            zero_division=0
        )
    )

    print(
        "Accuracy:",
        round(accuracy_score(labels, predictions), 4)
    )

    print(
        "ROC-AUC:",
        round(roc_auc_score(labels, scores), 4)
    )

    print(
        "PR-AUC:",
        round(average_precision_score(labels, scores), 4)
    )

    print(
        "Predicted anomalies:",
        int(predictions.sum())
    )


# ==================================================
# 7. EVALUATE EXISTING MODEL
# ==================================================

print("\nEvaluating existing model...")

existing_model = joblib.load(
    EXISTING_MODEL_PATH
)

existing_scores = -existing_model.decision_function(
    test_data
)

existing_predictions = (
    existing_model.predict(test_data) == -1
).astype(int)

evaluate_model(
    "EXISTING MODEL",
    test_labels,
    existing_predictions,
    existing_scores
)


# ==================================================
# 8. EVALUATE NEW CALIBRATED MODEL
# ==================================================

print("\nEvaluating new calibrated model...")

new_test_scores = -new_model.decision_function(
    test_data
)

new_predictions = (
    new_test_scores >= anomaly_threshold
).astype(int)

evaluate_model(
    "NEW CALIBRATED MODEL",
    test_labels,
    new_predictions,
    new_test_scores
)


# ==================================================
# 9. SAVE EXPERIMENTAL MODEL
# ==================================================

print("\nSaving experimental model...")

model_bundle = {
    "pipeline": new_model,
    "anomaly_score_threshold": anomaly_threshold,
    "feature_columns": FEATURE_COLUMNS,
    "calibration_quantile": CALIBRATION_QUANTILE,
    "training_ratio": TRAIN_RATIO,
}

joblib.dump(
    model_bundle,
    NEW_MODEL_PATH
)

print("Experimental model saved:", NEW_MODEL_PATH)
print("Original model remains unchanged.")

print("\nExperiment completed successfully.")
