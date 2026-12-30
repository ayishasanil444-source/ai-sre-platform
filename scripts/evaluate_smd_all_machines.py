
import sys
import csv
from pathlib import Path

import joblib
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "OmniAnomaly-master"))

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

MODEL_PATH = (
    PROJECT_ROOT
    / "ml"
    / "smd_isolation_forest_calibrated.pkl"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "ml"
    / "smd_all_machines_results.csv"
)

TRAINING_RATIO = 0.70

POT_Q = 0.005
POT_LEVEL = 0.02


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

print("\nLoading calibrated Isolation Forest...")

bundle = joblib.load(MODEL_PATH)

model = bundle["pipeline"]
feature_columns = bundle["feature_columns"]

if_threshold = float(
    bundle["anomaly_score_threshold"]
)

print("Model loaded successfully.")
print("Expected features:", len(feature_columns))
print("Isolation Forest threshold:", if_threshold)


# --------------------------------------------------
# METRIC CALCULATION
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


def evaluate_event_adjusted(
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


# --------------------------------------------------
# DISCOVER MACHINES
# --------------------------------------------------

train_files = sorted(
    (DATA_ROOT / "train").glob("machine-*.txt")
)

machines = [
    file.stem
    for file in train_files
    if (DATA_ROOT / "test" / f"{file.stem}.txt").exists()
    and (
        DATA_ROOT / "test_label" / f"{file.stem}.txt"
    ).exists()
]

print("\nMachines available:", len(machines))


# --------------------------------------------------
# EVALUATE EACH MACHINE
# --------------------------------------------------

all_results = []

for machine in machines:

    print("\n" + "=" * 60)
    print("Evaluating:", machine)
    print("=" * 60)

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
            raise ValueError("No anomaly labels found for this machine.")

        split_index = int(
            len(train_data) * TRAINING_RATIO
        )

        if split_index < 100:
            raise ValueError("Insufficient training observations.")

        calibration_data = train_data[:split_index]

        # Generate Isolation Forest scores.
        calibration_scores = model.decision_function(
            calibration_data
        )

        test_scores = model.decision_function(
            test_data
        )

        # --------------------------------------------------
        # ISOLATION FOREST
        # --------------------------------------------------

        if_predictions = (
            -test_scores >= if_threshold
        ).astype(int)

        if_point = calculate_metrics(
            labels,
            if_predictions
        )

        if_event = evaluate_event_adjusted(
            test_scores,
            labels,
            threshold=-if_threshold
        )

        # --------------------------------------------------
        # CORRECTED STATIC POT
        # --------------------------------------------------

        pot = SPOT(POT_Q)

        pot.fit(
            calibration_scores,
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

        pot_event = evaluate_event_adjusted(
            test_scores,
            labels,
            threshold=pot_threshold
        )

        # --------------------------------------------------
        # SAVE RESULTS
        # --------------------------------------------------

        result = {
            "machine": machine,
            "test_observations": len(test_data),
            "actual_anomalies": int(labels.sum()),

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

        print(
            f"Isolation Forest F1: {if_point['f1']:.4f}"
        )
        print(
            f"Isolation Forest Event F1: {if_event['f1']:.4f}"
        )
        print(
            f"Corrected POT F1: {pot_point['f1']:.4f}"
        )
        print(
            f"Corrected POT Event F1: {pot_event['f1']:.4f}"
        )

    except Exception as error:

        print("SKIPPED:", machine)
        print("Reason:", str(error))


# --------------------------------------------------
# SAVE CSV RESULTS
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
print("MULTI-MACHINE MACRO AVERAGE RESULTS")
print("=" * 65)

for column in metric_columns:

    average = np.mean([
        result[column]
        for result in all_results
    ])

    print(f"{column}: {average:.4f}")


print("\nSuccessfully evaluated machines:", len(all_results))
print("Results saved to:", OUTPUT_PATH)
print("\nMulti-machine evaluation completed.")
