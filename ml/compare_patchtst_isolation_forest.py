
import csv
import json
from pathlib import Path

import numpy as np

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = (
    PROJECT_ROOT
    / "OmniAnomaly-master"
    / "ServerMachineDataset"
)

MACHINE_ID = "machine-1-1"

PATCHTST_DIRECTORY = (
    PROJECT_ROOT
    / "ml"
    / "patchtst_models"
    / MACHINE_ID
)

PATCHTST_PREDICTIONS_PATH = (
    PATCHTST_DIRECTORY
    / "test_predictions.csv"
)

OUTPUT_JSON = (
    PATCHTST_DIRECTORY
    / "fair_comparison_results.json"
)

OUTPUT_CSV = (
    PATCHTST_DIRECTORY
    / "fair_comparison_results.csv"
)

TRAINING_RATIO = 0.80
THRESHOLD_PERCENTILE = 99.0
CONTEXT_LENGTH = 64
RANDOM_STATE = 42


# --------------------------------------------------
# METRIC CALCULATION
# --------------------------------------------------

def calculate_metrics(labels, predictions, scores):

    labels = np.asarray(labels).astype(int)
    predictions = np.asarray(predictions).astype(int)
    scores = np.asarray(scores, dtype=float)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),
        "precision": float(
            precision_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "f1_score": float(
            f1_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "roc_auc": float(
            roc_auc_score(labels, scores)
        ),
        "confusion_matrix": [
            [int(tn), int(fp)],
            [int(fn), int(tp)],
        ],
        "predicted_anomalies": int(predictions.sum()),
        "actual_anomalies": int(labels.sum()),
    }


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_dataset():

    train_path = (
        DATA_ROOT
        / "train"
        / f"{MACHINE_ID}.txt"
    )

    test_path = (
        DATA_ROOT
        / "test"
        / f"{MACHINE_ID}.txt"
    )

    label_path = (
        DATA_ROOT
        / "test_label"
        / f"{MACHINE_ID}.txt"
    )

    train_data = np.loadtxt(
        train_path,
        delimiter=",",
    )

    test_data = np.loadtxt(
        test_path,
        delimiter=",",
    )

    labels = np.loadtxt(
        label_path,
        delimiter=",",
    ).reshape(-1).astype(int)

    if train_data.ndim != 2:
        raise ValueError("Training data must be 2D.")

    if test_data.ndim != 2:
        raise ValueError("Test data must be 2D.")

    if train_data.shape[1] != 38:
        raise ValueError(
            f"Expected 38 training features, "
            f"found {train_data.shape[1]}."
        )

    if test_data.shape[1] != 38:
        raise ValueError(
            f"Expected 38 test features, "
            f"found {test_data.shape[1]}."
        )

    if len(test_data) != len(labels):
        raise ValueError(
            "Test observations and labels do not match."
        )

    if not np.isfinite(train_data).all():
        raise ValueError("Training data contains invalid values.")

    if not np.isfinite(test_data).all():
        raise ValueError("Test data contains invalid values.")

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must contain only 0 and 1.")

    return train_data, test_data, labels


# --------------------------------------------------
# LOAD SAVED PATCHTST PREDICTIONS
# --------------------------------------------------

def load_patchtst_predictions(expected_labels):

    if not PATCHTST_PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            "PatchTST predictions were not found."
        )

    time_indices = []
    labels = []
    scores = []
    predictions = []

    with open(
        PATCHTST_PREDICTIONS_PATH,
        "r",
        encoding="utf-8",
        newline="",
    ) as csv_file:

        reader = csv.DictReader(csv_file)

        required_columns = {
            "time_index",
            "true_label",
            "anomaly_score",
            "predicted_label",
        }

        if not required_columns.issubset(
            set(reader.fieldnames or [])
        ):
            raise ValueError(
                "PatchTST CSV is missing required columns."
            )

        for row in reader:

            time_indices.append(
                int(row["time_index"])
            )

            labels.append(
                int(row["true_label"])
            )

            scores.append(
                float(row["anomaly_score"])
            )

            predictions.append(
                int(row["predicted_label"])
            )

    time_indices = np.asarray(time_indices)
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    predictions = np.asarray(predictions)

    expected_indices = np.arange(
        CONTEXT_LENGTH,
        CONTEXT_LENGTH + len(expected_labels),
    )

    if not np.array_equal(
        time_indices,
        expected_indices,
    ):
        raise ValueError(
            "PatchTST test indices are not correctly aligned."
        )

    if not np.array_equal(labels, expected_labels):
        raise ValueError(
            "PatchTST labels do not match the original SMD labels."
        )

    if not np.isfinite(scores).all():
        raise ValueError(
            "PatchTST anomaly scores contain invalid values."
        )

    return labels, scores, predictions


# --------------------------------------------------
# TRAIN ISOLATION FOREST
# --------------------------------------------------

def evaluate_isolation_forest(
    train_data,
    test_data,
    labels,
):

    split_index = int(
        len(train_data) * TRAINING_RATIO
    )

    training_data = train_data[:split_index]
    validation_data = train_data[split_index:]

    print("\nIsolation Forest configuration")
    print("-" * 45)
    print("Training observations:", len(training_data))
    print("Validation observations:", len(validation_data))
    print("Input features:", training_data.shape[1])

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        (
            "isolation_forest",
            IsolationForest(
                n_estimators=100,
                contamination="auto",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ])

    print("\nTraining Isolation Forest...")

    pipeline.fit(training_data)

    validation_scores = pipeline.decision_function(
        validation_data
    )

    validation_anomaly_scores = -validation_scores

    threshold = float(
        np.percentile(
            validation_anomaly_scores,
            THRESHOLD_PERCENTILE,
        )
    )

    print(
        "Validation anomaly threshold:",
        round(threshold, 6),
    )

    test_scores = pipeline.decision_function(
        test_data
    )

    # Convert Isolation Forest scores so that
    # higher values represent more anomalous observations.

    test_anomaly_scores = -test_scores

    # Match PatchTST's exact test evaluation indices.
    aligned_scores = test_anomaly_scores[CONTEXT_LENGTH:]

    aligned_labels = labels[CONTEXT_LENGTH:]

    predictions = (
        aligned_scores >= threshold
    ).astype(int)

    metrics = calculate_metrics(
        aligned_labels,
        predictions,
        aligned_scores,
    )

    return {
        "method": "Isolation Forest",
        "training_observations": len(training_data),
        "validation_observations": len(validation_data),
        "input_features": train_data.shape[1],
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "anomaly_threshold": threshold,
        "test_windows": len(aligned_labels),
        **metrics,
    }


# --------------------------------------------------
# MAIN COMPARISON
# --------------------------------------------------

def main():

    print("\n" + "=" * 65)
    print("PATCHTST VS ISOLATION FOREST")
    print("FAIR MODEL COMPARISON")
    print("=" * 65)

    train_data, test_data, labels = load_dataset()

    print("\nDataset loaded successfully.")
    print("Training shape:", train_data.shape)
    print("Test shape:", test_data.shape)

    aligned_labels = labels[CONTEXT_LENGTH:]

    patch_labels, patch_scores, patch_predictions = (
        load_patchtst_predictions(aligned_labels)
    )

    patchtst_metrics = calculate_metrics(
        patch_labels,
        patch_predictions,
        patch_scores,
    )

    patchtst_result = {
        "method": "PatchTST",
        "training_observations": int(
            len(train_data) * TRAINING_RATIO
        ),
        "validation_observations": (
            len(train_data)
            - int(len(train_data) * TRAINING_RATIO)
        ),
        "input_features": 38,
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "anomaly_threshold": 1.6476647377014162,
        "test_windows": len(patch_labels),
        **patchtst_metrics,
    }

    isolation_forest_result = evaluate_isolation_forest(
        train_data,
        test_data,
        labels,
    )

    # --------------------------------------------------
    # VERIFY FAIR ALIGNMENT
    # --------------------------------------------------

    if (
        isolation_forest_result["test_windows"]
        != patchtst_result["test_windows"]
    ):
        raise ValueError(
            "The models were evaluated on different test sizes."
        )

    if (
        isolation_forest_result["input_features"]
        != patchtst_result["input_features"]
    ):
        raise ValueError(
            "The models used different feature counts."
        )

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    results = [
        isolation_forest_result,
        patchtst_result,
    ]

    output = {
        "experiment": "PatchTST vs Isolation Forest",
        "machine": MACHINE_ID,
        "dataset": "ServerMachineDataset",
        "training_ratio": TRAINING_RATIO,
        "validation_ratio": 1 - TRAINING_RATIO,
        "input_features": 38,
        "context_length": CONTEXT_LENGTH,
        "test_start_index": CONTEXT_LENGTH,
        "test_windows": len(aligned_labels),
        "results": results,
        "comparison_note": (
            "Both models use the same machine, 38 input features, "
            "80/20 chronological training-validation split, "
            "99th-percentile threshold calibration and aligned "
            "test observations. PatchTST was trained previously; "
            "Isolation Forest was retrained for this comparison."
        ),
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8",
    ) as json_file:

        json.dump(
            output,
            json_file,
            indent=4,
        )

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(results)

    # --------------------------------------------------
    # DISPLAY COMPARISON
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("FINAL MODEL COMPARISON")
    print("=" * 65)

    for result in results:

        print("\n" + result["method"])
        print("-" * 45)

        print(
            "Accuracy:",
            f'{result["accuracy"]:.4f}',
        )

        print(
            "Precision:",
            f'{result["precision"]:.4f}',
        )

        print(
            "Recall:",
            f'{result["recall"]:.4f}',
        )

        print(
            "F1-score:",
            f'{result["f1_score"]:.4f}',
        )

        print(
            "ROC-AUC:",
            f'{result["roc_auc"]:.4f}',
        )

        print(
            "Confusion matrix:",
            result["confusion_matrix"],
        )

    print("\nResults saved:")
    print(OUTPUT_JSON)
    print(OUTPUT_CSV)

    print("\nFair comparison completed.")


if __name__ == "__main__":
    main()
