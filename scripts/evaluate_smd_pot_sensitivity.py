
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

DETAIL_OUTPUT_PATH = (
    PROJECT_ROOT
    / "ml"
    / "smd_pot_sensitivity_details.csv"
)

SUMMARY_OUTPUT_PATH = (
    PROJECT_ROOT
    / "ml"
    / "smd_pot_sensitivity_summary.csv"
)

TRAINING_RATIO = 0.70
IF_VALIDATION_QUANTILE = 95

POT_Q_VALUES = [
    0.001,
    0.005,
    0.01,
]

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
print("POT q values:", POT_Q_VALUES)
print("POT level:", POT_LEVEL)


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
        "accuracy": accuracy_score(
            labels, predictions
        ),
        "precision": precision_score(
            labels,
            predictions,
            zero_division=0
        ),
        "recall": recall_score(
            labels,
            predictions,
            zero_division=0
        ),
        "f1": f1_score(
            labels,
            predictions,
            zero_division=0
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "predicted_anomalies": int(
            predictions.sum()
        ),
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


def get_confusion_matrix(metrics):

    return np.array([
        [metrics["tn"], metrics["fp"]],
        [metrics["fn"], metrics["tp"]]
    ], dtype=np.int64)


def calculate_pooled_metrics(matrix):

    tn, fp, fn, tp = matrix.ravel()

    precision = (
        tp / (tp + fp)
        if tp + fp > 0 else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0 else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    accuracy = (
        (tn + tp) / matrix.sum()
        if matrix.sum() > 0 else 0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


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

print("\nMachines found:", len(machines))


# --------------------------------------------------
# RESULTS STORAGE
# --------------------------------------------------

detail_results = []

# Store per-machine Isolation Forest baseline once.
if_results = []

# Store confusion matrices for pooled results.
pooled = {}

for q in POT_Q_VALUES:

    pooled[q] = {
        "point": np.zeros((2, 2), dtype=np.int64),
        "event": np.zeros((2, 2), dtype=np.int64),
    }

pooled_if = {
    "point": np.zeros((2, 2), dtype=np.int64),
    "event": np.zeros((2, 2), dtype=np.int64),
}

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
            raise ValueError(
                "Unexpected dataset dimensions."
            )

        if train_data.shape[1] <= max(feature_columns):
            raise ValueError(
                "Training feature dimension mismatch."
            )

        if test_data.shape[1] <= max(feature_columns):
            raise ValueError(
                "Test feature dimension mismatch."
            )

        train_data = train_data[:, feature_columns]
        test_data = test_data[:, feature_columns]

        if len(test_data) != len(labels):
            raise ValueError(
                "Test and label lengths do not match."
            )

        if not np.isin(labels, [0, 1]).all():
            raise ValueError(
                "Labels must contain only 0 and 1."
            )

        if labels.sum() == 0:
            raise ValueError(
                "No anomaly labels in test data."
            )

        split_index = int(
            len(train_data) * TRAINING_RATIO
        )

        training_data = train_data[:split_index]
        validation_data = train_data[split_index:]

        if (
            len(training_data) < 100
            or len(validation_data) < 100
        ):
            raise ValueError(
                "Insufficient training or validation data."
            )

        print("Training observations:", len(training_data))
        print("Validation observations:", len(validation_data))
        print("Test observations:", len(test_data))
        print("Actual anomalies:", int(labels.sum()))

        # --------------------------------------------------
        # 1. TRAIN ISOLATION FOREST ONCE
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
        # 2. GENERATE SCORES ONCE
        # --------------------------------------------------

        validation_scores = pipeline.decision_function(
            validation_data
        )

        test_scores = pipeline.decision_function(
            test_data
        )

        # --------------------------------------------------
        # 3. ISOLATION FOREST BASELINE
        # --------------------------------------------------

        validation_anomaly_scores = -validation_scores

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

        pooled_if["point"] += get_confusion_matrix(
            if_point
        )

        pooled_if["event"] += get_confusion_matrix(
            if_event
        )

        if_results.append({
            "machine": machine,
            "if_point_f1": if_point["f1"],
            "if_event_f1": if_event["f1"],
            "if_precision": if_point["precision"],
            "if_recall": if_point["recall"],
            "if_event_precision": if_event["precision"],
            "if_event_recall": if_event["recall"],
            "if_latency": if_event["latency"],
        })

        print("\nIsolation Forest baseline")
        print("Point F1:", round(if_point["f1"], 4))
        print("Event F1:", round(if_event["f1"], 4))

        # --------------------------------------------------
        # 4. TEST EACH POT q VALUE
        # --------------------------------------------------

        for q in POT_Q_VALUES:

            print("\nTesting POT q =", q)

            pot = SPOT(q)

            # Use the same held-out validation observations
            # for POT initialization in every experiment.
            #
            # Copies prevent one SPOT experiment from
            # modifying arrays used by another experiment.
            pot.fit(
                validation_scores.copy(),
                test_scores.copy()
            )

            pot.initialize(
                level=POT_LEVEL,
                min_extrema=True,
                verbose=False
            )

            pot_threshold = -float(
                pot.extreme_quantile
            )

            # Point-wise predictions.
            pot_predictions = (
                test_scores < pot_threshold
            ).astype(int)

            pot_point = calculate_metrics(
                labels,
                pot_predictions
            )

            # Event-adjusted predictions.
            pot_event = calculate_event_metrics(
                test_scores,
                labels,
                threshold=pot_threshold
            )

            # Add to pooled confusion matrices.
            pooled[q]["point"] += get_confusion_matrix(
                pot_point
            )

            pooled[q]["event"] += get_confusion_matrix(
                pot_event
            )

            # Save detailed machine-level results.
            detail_results.append({
                "machine": machine,
                "pot_q": q,
                "pot_level": POT_LEVEL,
                "pot_threshold": pot_threshold,
                "point_accuracy": pot_point["accuracy"],
                "point_precision": pot_point["precision"],
                "point_recall": pot_point["recall"],
                "point_f1": pot_point["f1"],
                "event_precision": pot_event["precision"],
                "event_recall": pot_event["recall"],
                "event_f1": pot_event["f1"],
                "event_latency": pot_event["latency"],
                "actual_anomalies": int(labels.sum()),
            })

            print(
                "Threshold:",
                round(pot_threshold, 6)
            )

            print(
                "Point F1:",
                round(pot_point["f1"], 4)
            )

            print(
                "Event F1:",
                round(pot_event["f1"], 4)
            )

        successful_machines += 1

    except Exception as error:

        skipped_machines.append({
            "machine": machine,
            "reason": str(error)
        })

        print("\nSKIPPED:", machine)
        print("Reason:", str(error))


# --------------------------------------------------
# SAVE DETAILED RESULTS
# --------------------------------------------------

if not detail_results:
    raise RuntimeError(
        "No machines were evaluated successfully."
    )

with open(
    DETAIL_OUTPUT_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as csv_file:

    writer = csv.DictWriter(
        csv_file,
        fieldnames=detail_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(detail_results)


# --------------------------------------------------
# MACRO AVERAGES AND POOLED SUMMARY
# --------------------------------------------------

summary_results = []

print("\n\n" + "=" * 75)
print("ISOLATION FOREST BASELINE")
print("=" * 75)

if_macro_point_f1 = np.mean([
    result["if_point_f1"]
    for result in if_results
])

if_macro_event_f1 = np.mean([
    result["if_event_f1"]
    for result in if_results
])

print("Macro point F1:", round(if_macro_point_f1, 4))
print("Macro event F1:", round(if_macro_event_f1, 4))

if_pooled_point = calculate_pooled_metrics(
    pooled_if["point"]
)

if_pooled_event = calculate_pooled_metrics(
    pooled_if["event"]
)

print("\nPooled point F1:", round(if_pooled_point["f1"], 4))
print("Pooled event F1:", round(if_pooled_event["f1"], 4))

summary_results.append({
    "method": "Isolation Forest",
    "pot_q": "",
    "macro_point_f1": if_macro_point_f1,
    "macro_event_f1": if_macro_event_f1,
    "macro_point_precision": np.mean([
        result["if_precision"] for result in if_results
    ]),
    "macro_point_recall": np.mean([
        result["if_recall"] for result in if_results
    ]),
    "macro_event_precision": np.mean([
        result["if_event_precision"] for result in if_results
    ]),
    "macro_event_recall": np.mean([
        result["if_event_recall"] for result in if_results
    ]),
    "macro_event_latency": np.mean([
        result["if_latency"] for result in if_results
    ]),
    "pooled_point_f1": if_pooled_point["f1"],
    "pooled_event_f1": if_pooled_event["f1"],
    "pooled_point_precision": if_pooled_point["precision"],
    "pooled_point_recall": if_pooled_point["recall"],
    "pooled_event_precision": if_pooled_event["precision"],
    "pooled_event_recall": if_pooled_event["recall"],
})


for q in POT_Q_VALUES:

    q_results = [
        result
        for result in detail_results
        if result["pot_q"] == q
    ]

    print("\n\n" + "=" * 75)
    print("POT SENSITIVITY RESULTS: q =", q)
    print("=" * 75)

    macro_point_f1 = np.mean([
        result["point_f1"]
        for result in q_results
    ])

    macro_event_f1 = np.mean([
        result["event_f1"]
        for result in q_results
    ])

    macro_point_precision = np.mean([
        result["point_precision"]
        for result in q_results
    ])

    macro_point_recall = np.mean([
        result["point_recall"]
        for result in q_results
    ])

    macro_event_precision = np.mean([
        result["event_precision"]
        for result in q_results
    ])

    macro_event_recall = np.mean([
        result["event_recall"]
        for result in q_results
    ])

    macro_event_latency = np.mean([
        result["event_latency"]
        for result in q_results
    ])

    pooled_point = calculate_pooled_metrics(
        pooled[q]["point"]
    )

    pooled_event = calculate_pooled_metrics(
        pooled[q]["event"]
    )

    print("\nMacro metrics")
    print("Point precision:", round(macro_point_precision, 4))
    print("Point recall:", round(macro_point_recall, 4))
    print("Point F1:", round(macro_point_f1, 4))
    print("Event precision:", round(macro_event_precision, 4))
    print("Event recall:", round(macro_event_recall, 4))
    print("Event F1:", round(macro_event_f1, 4))
    print("Event latency:", round(macro_event_latency, 4))

    print("\nPooled metrics")
    print("Point precision:", round(pooled_point["precision"], 4))
    print("Point recall:", round(pooled_point["recall"], 4))
    print("Point F1:", round(pooled_point["f1"], 4))
    print("Event precision:", round(pooled_event["precision"], 4))
    print("Event recall:", round(pooled_event["recall"], 4))
    print("Event F1:", round(pooled_event["f1"], 4))

    summary_results.append({
        "method": "POT",
        "pot_q": q,
        "macro_point_f1": macro_point_f1,
        "macro_event_f1": macro_event_f1,
        "macro_point_precision": macro_point_precision,
        "macro_point_recall": macro_point_recall,
        "macro_event_precision": macro_event_precision,
        "macro_event_recall": macro_event_recall,
        "macro_event_latency": macro_event_latency,
        "pooled_point_f1": pooled_point["f1"],
        "pooled_event_f1": pooled_event["f1"],
        "pooled_point_precision": pooled_point["precision"],
        "pooled_point_recall": pooled_point["recall"],
        "pooled_event_precision": pooled_event["precision"],
        "pooled_event_recall": pooled_event["recall"],
    })


# --------------------------------------------------
# SAVE SUMMARY
# --------------------------------------------------

with open(
    SUMMARY_OUTPUT_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as csv_file:

    writer = csv.DictWriter(
        csv_file,
        fieldnames=summary_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(summary_results)


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n\n" + "=" * 75)
print("FINAL SUMMARY")
print("=" * 75)

print("Successfully evaluated:", successful_machines)
print("Skipped machines:", len(skipped_machines))

if skipped_machines:

    print("\nSkipped machine details:")

    for item in skipped_machines:
        print(
            item["machine"],
            "-",
            item["reason"]
        )

print("\nDetailed results saved to:")
print(DETAIL_OUTPUT_PATH)

print("\nSummary results saved to:")
print(SUMMARY_OUTPUT_PATH)

print("\nPOT sensitivity experiment completed.")
