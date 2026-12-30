
import sys
import csv
from pathlib import Path

import joblib
import numpy as np

from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "OmniAnomaly-master")
)

from omni_anomaly.spot import SPOT
from omni_anomaly.eval_methods import adjust_predicts


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_ROOT = (
    PROJECT_ROOT
    / "OmniAnomaly-master"
    / "ServerMachineDataset"
)

REFERENCE_MODEL_PATH = (
    PROJECT_ROOT
    / "ml"
    / "smd_isolation_forest_calibrated.pkl"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "ml"
    / "smd_per_machine_calibrated_results.csv"
)

TRAINING_RATIO = 0.70
IF_VALIDATION_QUANTILE = 95

POT_Q = 0.005
POT_LEVEL = 0.02

RANDOM_STATE = 42


# --------------------------------------------------
# LOAD FEATURE CONFIGURATION
# --------------------------------------------------

print("\nLoading SMD feature configuration...")

reference_bundle = joblib.load(
    REFERENCE_MODEL_PATH
)

feature_columns = reference_bundle["feature_columns"]

print("Selected features:", len(feature_columns))


# --------------------------------------------------
# METRIC FUNCTIONS
# --------------------------------------------------

def calculate_metrics(labels, predictions):

    predictions = np.asarray(predictions).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(
            labels, predictions, zero_division=0
        ),
        "recall": recall_score(
            labels, predictions, zero_division=0
        ),
        "f1": f1_score(
            labels, predictions, zero_division=0
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "predicted_anomalies": int(predictions.sum()),
    }


def calculate_event_metrics(
    scores,
    labels,
    threshold
):

    adjusted_predictions, latency = adjust_predicts(
        scores,
        labels,
        threshold=threshold,
        calc_latency=True
    )

    metrics = calculate_metrics(
        labels,
        adjusted_predictions
    )

    metrics["latency"] = float(latency)

    return metrics


def confusion_from_metrics(metrics):

    return np.array([
        [metrics["tn"], metrics["fp"]],
        [metrics["fn"], metrics["tp"]]
    ], dtype=np.int64)


# --------------------------------------------------
# DISCOVER MACHINES
# --------------------------------------------------

train_files = sorted(
    (DATA_ROOT / "train").glob("machine-*.txt")
)

machines = [
    file.stem
    for file in train_files
    if (
        DATA_ROOT / "test" / f"{file.stem}.txt"
    ).exists()
    and (
        DATA_ROOT / "test_label" / f"{file.stem}.txt"
    ).exists()
]

print("Machines found:", len(machines))


# --------------------------------------------------
# RESULTS STORAGE
# --------------------------------------------------

all_results = []

total_if_confusion = np.zeros((2, 2), dtype=np.int64)
total_pot_confusion = np.zeros((2, 2), dtype=np.int64)

total_if_event_confusion = np.zeros((2, 2), dtype=np.int64)
total_pot_event_confusion = np.zeros((2, 2), dtype=np.int64)

successful_machines = 0
skipped_machines = []


# --------------------------------------------------
# PROCESS EACH MACHINE
# --------------------------------------------------

for machine in machines:

    print("\n" + "=" * 65)
    print("MACHINE:", machine)
    print("=" * 65)

    try:

        train_data = np.loadtxt(
            DATA_ROOT / "train" / f"{machine}.txt",
            delimiter=","
        )

        test_data = np.loadtxt(
            DATA_ROOT / "test" / f"{machine}.txt",
            delimiter=","
        )

        labels = np.loadtxt(
            DATA_ROOT / "test_label" / f"{machine}.txt",
            delimiter=","
        ).reshape(-1).astype(int)

        if train_data.ndim != 2 or test_data.ndim != 2:
            raise ValueError("Unexpected dataset dimensions.")

        if train_data.shape[1] <= max(feature_columns):
            raise ValueError("Training feature dimension mismatch.")

        if test_data.shape[1] <= max(feature_columns):
            raise ValueError("Test feature dimension mismatch.")

        train_data = train_data[:, feature_columns]
        test_data = test_data[:, feature_columns]

        if len(test_data) != len(labels):
            raise ValueError("Test and label lengths do not match.")

        if not np.isin(labels, [0, 1]).all():
            raise ValueError("Labels must contain only 0 and 1.")

        if labels.sum() == 0:
            raise ValueError("No anomaly labels in test data.")

        split_index = int(
            len(train_data) * TRAINING_RATIO
        )

        training_data = train_data[:split_index]
        validation_data = train_data[split_index:]

        if len(training_data) < 100 or len(validation_data) < 100:
            raise ValueError("Insufficient training or validation data.")

        print("Training observations:", len(training_data))
        print("Validation observations:", len(validation_data))
        print("Test observations:", len(test_data))
        print("Actual test anomalies:", int(labels.sum()))

        # --------------------------------------------------
        # 1. TRAIN ISOLATION FOREST
        # --------------------------------------------------

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            (
                "isolation_forest",
                IsolationForest(
                    n_estimators=100,
                    contamination="auto",
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                )
            )
        ])

        pipeline.fit(training_data)

        # --------------------------------------------------
        # 2. GENERATE VALIDATION AND TEST SCORES
        # --------------------------------------------------

        validation_scores = pipeline.decision_function(
            validation_data
        )

        test_scores = pipeline.decision_function(
            test_data
        )

        # Lower Isolation Forest scores indicate more anomalous data.
        validation_anomaly_scores = -validation_scores

        # --------------------------------------------------
        # 3. ISOLATION FOREST THRESHOLD CALIBRATION
        # --------------------------------------------------

        if_threshold = float(
            np.percentile(
                validation_anomaly_scores,
                IF_VALIDATION_QUANTILE
            )
        )

        if_predictions = (
            -test_scores >= if_threshold
        ).astype(int)

        if_point = calculate_metrics(
            labels,
            if_predictions
        )

        if_event = calculate_event_metrics(
            test_scores,
            labels,
            threshold=-if_threshold
        )

        # --------------------------------------------------
        # 4. POT CALIBRATION USING HELD-OUT VALIDATION SCORES
        # --------------------------------------------------

        pot = SPOT(POT_Q)

        # IMPORTANT:
        # POT initialization uses the same held-out validation
        # scores used to calibrate Isolation Forest.
        # Test scores are used only as the evaluation stream.
        pot.fit(
            validation_scores,
            test_scores
        )

        pot.initialize(
            level=POT_LEVEL,
            min_extrema=True,
            verbose=False
        )

        pot_threshold = -float(
            pot.extreme_quantile
        )

        pot_predictions = (
            test_scores < pot_threshold
        ).astype(int)

        pot_point = calculate_metrics(
            labels,
            pot_predictions
        )

        pot_event = calculate_event_metrics(
            test_scores,
            labels,
            threshold=pot_threshold
        )

        # --------------------------------------------------
        # 5. ACCUMULATE CONFUSION MATRICES
        # --------------------------------------------------

        total_if_confusion += confusion_from_metrics(
            if_point
        )

        total_pot_confusion += confusion_from_metrics(
            pot_point
        )

        total_if_event_confusion += confusion_from_metrics(
            if_event
        )

        total_pot_event_confusion += confusion_from_metrics(
            pot_event
        )

        # --------------------------------------------------
        # 6. STORE MACHINE RESULTS
        # --------------------------------------------------

        result = {
            "machine": machine,
            "train_observations": len(training_data),
            "validation_observations": len(validation_data),
            "test_observations": len(test_data),
            "actual_anomalies": int(labels.sum()),

            "if_threshold": if_threshold,
            "if_accuracy": if_point["accuracy"],
            "if_precision": if_point["precision"],
            "if_recall": if_point["recall"],
            "if_f1": if_point["f1"],
            "if_event_precision": if_event["precision"],
            "if_event_recall": if_event["recall"],
            "if_event_f1": if_event["f1"],
            "if_latency": if_event["latency"],

            "pot_threshold": pot_threshold,
            "pot_accuracy": pot_point["accuracy"],
            "pot_precision": pot_point["precision"],
            "pot_recall": pot_point["recall"],
            "pot_f1": pot_point["f1"],
            "pot_event_precision": pot_event["precision"],
            "pot_event_recall": pot_event["recall"],
            "pot_event_f1": pot_event["f1"],
            "pot_latency": pot_event["latency"],
        }

        all_results.append(result)
        successful_machines += 1

        print("\nIsolation Forest")
        print("Point F1:", round(if_point["f1"], 4))
        print("Event F1:", round(if_event["f1"], 4))
        print("Event latency:", round(if_event["latency"], 4))

        print("\nCorrected Static POT")
        print("Threshold:", round(pot_threshold, 6))
        print("Point F1:", round(pot_point["f1"], 4))
        print("Event F1:", round(pot_event["f1"], 4))
        print("Event latency:", round(pot_event["latency"], 4))

    except Exception as error:

        skipped_machines.append({
            "machine": machine,
            "reason": str(error)
        })

        print("\nSKIPPED:", machine)
        print("Reason:", str(error))


# --------------------------------------------------
# SAVE PER-MACHINE RESULTS
# --------------------------------------------------

if not all_results:
    raise RuntimeError("No machines were evaluated successfully.")

with open(
    OUTPUT_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as csv_file:

    writer = csv.DictWriter(
        csv_file,
        fieldnames=all_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(all_results)


# --------------------------------------------------
# MACRO AVERAGES
# --------------------------------------------------

metric_columns = [
    "if_accuracy",
    "if_precision",
    "if_recall",
    "if_f1",
    "if_event_precision",
    "if_event_recall",
    "if_event_f1",
    "if_latency",
    "pot_accuracy",
    "pot_precision",
    "pot_recall",
    "pot_f1",
    "pot_event_precision",
    "pot_event_recall",
    "pot_event_f1",
    "pot_latency",
]

print("\n\n" + "=" * 65)
print("PER-MACHINE MACRO AVERAGES")
print("=" * 65)

for column in metric_columns:

    average = np.mean([
        result[column]
        for result in all_results
    ])

    print(f"{column}: {average:.4f}")


# --------------------------------------------------
# POOLED METRICS
# --------------------------------------------------

def print_pooled_metrics(name, matrix):

    tn, fp, fn, tp = matrix.ravel()

    precision = (
        tp / (tp + fp)
        if tp + fp else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    accuracy = (
        (tn + tp) / matrix.sum()
        if matrix.sum() else 0
    )

    print(f"\n{name}")
    print("Confusion matrix:")
    print(matrix)
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))


print("\n\n" + "=" * 65)
print("POOLED POINT-WISE RESULTS")
print("=" * 65)

print_pooled_metrics(
    "Isolation Forest",
    total_if_confusion
)

print_pooled_metrics(
    "Corrected Static POT",
    total_pot_confusion
)


print("\n\n" + "=" * 65)
print("POOLED EVENT-ADJUSTED RESULTS")
print("=" * 65)

print_pooled_metrics(
    "Isolation Forest",
    total_if_event_confusion
)

print_pooled_metrics(
    "Corrected Static POT",
    total_pot_event_confusion
)


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n\n" + "=" * 65)
print("FINAL SUMMARY")
print("=" * 65)

print("Successfully evaluated:", successful_machines)
print("Skipped machines:", len(skipped_machines))

if skipped_machines:

    print("\nSkipped machine details:")

    for item in skipped_machines:
        print(item["machine"], "-", item["reason"])

print("\nResults saved to:")
print(OUTPUT_PATH)

print("\nHeld-out calibration evaluation completed.")
