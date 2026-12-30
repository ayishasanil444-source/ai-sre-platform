
import sys
from pathlib import Path

import joblib
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "OmniAnomaly-master"))

from omni_anomaly.spot import SPOT
from omni_anomaly.eval_methods import adjust_predicts


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_ROOT = PROJECT_ROOT / "OmniAnomaly-master" / "ServerMachineDataset"

MODEL_PATH = PROJECT_ROOT / "ml" / "smd_isolation_forest_calibrated.pkl"

MACHINE = "machine-1-1"

TRAINING_RATIO = 0.70

POT_Q = 0.005
POT_LEVEL = 0.02


# --------------------------------------------------
# LOAD MODEL AND DATA
# --------------------------------------------------

print("\nLoading model and SMD dataset...")

bundle = joblib.load(MODEL_PATH)

model = bundle["pipeline"]
feature_columns = bundle["feature_columns"]

train_data = np.loadtxt(
    DATA_ROOT / "train" / f"{MACHINE}.txt",
    delimiter=","
)

test_data = np.loadtxt(
    DATA_ROOT / "test" / f"{MACHINE}.txt",
    delimiter=","
)

test_labels = np.loadtxt(
    DATA_ROOT / "test_label" / f"{MACHINE}.txt",
    delimiter=","
).reshape(-1).astype(int)

train_data = train_data[:, feature_columns]
test_data = test_data[:, feature_columns]

if len(test_data) != len(test_labels):
    raise ValueError("Test data and labels have different lengths.")

if not np.isin(test_labels, [0, 1]).all():
    raise ValueError("Unexpected test label values.")

split_index = int(len(train_data) * TRAINING_RATIO)

training_data = train_data[:split_index]

training_scores = model.decision_function(training_data)
test_scores = model.decision_function(test_data)

print("\nDataset information")
print("-------------------")
print("Training observations:", len(training_data))
print("Test observations:", len(test_data))
print("Test anomalies:", int(test_labels.sum()))
print("Test normal observations:", int((test_labels == 0).sum()))


# --------------------------------------------------
# EVALUATION FUNCTIONS
# --------------------------------------------------

def print_metrics(name, predictions):

    predictions = np.asarray(predictions).astype(int)

    print(f"\n{name}")
    print("-" * len(name))

    print("Accuracy:", round(
        accuracy_score(test_labels, predictions), 4
    ))

    print("Precision:", round(
        precision_score(test_labels, predictions, zero_division=0), 4
    ))

    print("Recall:", round(
        recall_score(test_labels, predictions, zero_division=0), 4
    ))

    print("F1-score:", round(
        f1_score(test_labels, predictions, zero_division=0), 4
    ))

    print("Confusion matrix:")
    print(confusion_matrix(test_labels, predictions))

    print("Predicted anomalies:", int(predictions.sum()))


def evaluate_method(name, predictions, score_threshold):

    print_metrics(name + " - Point-wise", predictions)

    # Apply the original OmniAnomaly event adjustment.
    adjusted_predictions, latency = adjust_predicts(
        test_scores,
        test_labels,
        threshold=score_threshold,
        calc_latency=True
    )

    print_metrics(name + " - Event-adjusted", adjusted_predictions)

    print(
        "Detection latency (points):",
        round(float(latency), 4)
    )


# --------------------------------------------------
# 1. CALIBRATED ISOLATION FOREST
# --------------------------------------------------

print("\n\n1. CALIBRATED ISOLATION FOREST")

if_threshold = float(bundle["anomaly_score_threshold"])

if_predictions = (
    -test_scores >= if_threshold
).astype(int)

evaluate_method(
    "Calibrated Isolation Forest",
    if_predictions,
    score_threshold=-if_threshold
)


# --------------------------------------------------
# 2. CORRECTED STATIC POT
# --------------------------------------------------

print("\n\n2. CORRECTED STATIC POT")

pot = SPOT(POT_Q)

pot.fit(training_scores, test_scores)

pot.initialize(
    level=POT_LEVEL,
    min_extrema=True,
    verbose=True
)

pot_threshold = -float(pot.extreme_quantile)

pot_predictions = (
    test_scores < pot_threshold
).astype(int)

print("\nPOT threshold:", pot_threshold)

evaluate_method(
    "Corrected Static POT",
    pot_predictions,
    score_threshold=pot_threshold
)


# --------------------------------------------------
# 3. ORIGINAL OMNIANOMALY POT
# --------------------------------------------------

print("\n\n3. ORIGINAL OMNIANOMALY POT")

original_pot = SPOT(POT_Q)

original_pot.fit(training_scores, test_scores)

original_pot.initialize(
    level=POT_LEVEL,
    min_extrema=True,
    verbose=True
)

original_results = original_pot.run(dynamic=False)

original_threshold = -float(
    np.mean(original_results["thresholds"])
)

original_predictions = (
    test_scores < original_threshold
).astype(int)

print("\nOriginal POT threshold:", original_threshold)

evaluate_method(
    "Original OmniAnomaly POT",
    original_predictions,
    score_threshold=original_threshold
)


# --------------------------------------------------
# 4. SCORE-BASED METRICS
# --------------------------------------------------

print("\n\n4. SCORE-BASED METRICS")
print("---------------------")

anomaly_scores = -test_scores

print(
    "ROC-AUC:",
    round(roc_auc_score(test_labels, anomaly_scores), 4)
)

print(
    "PR-AUC:",
    round(average_precision_score(test_labels, anomaly_scores), 4)
)

print("\nEvent-adjusted evaluation completed.")
