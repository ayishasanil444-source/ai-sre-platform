
from pathlib import Path
import sys
import json
import warnings

import joblib
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OMNI_ROOT = PROJECT_ROOT / "OmniAnomaly-master"
DATA_ROOT = OMNI_ROOT / "ServerMachineDataset"

MODEL_PATH = PROJECT_ROOT / "ml" / "smd_isolation_forest_calibrated.pkl"

OUTPUT_PATH = PROJECT_ROOT / "ml" / "smd_pot_experiment_results.json"

# Import the original SPOT implementation.
sys.path.insert(0, str(OMNI_ROOT))

from omni_anomaly.spot import SPOT


# ---------------------------------------------------------
# EXPERIMENT CONFIGURATION
# ---------------------------------------------------------

TRAINING_RATIO = 0.70

POT_Q = 1e-3
POT_LEVEL = 0.02

RANDOM_DESCRIPTION = (
    "Original OmniAnomaly SPOT implementation "
    "applied to Isolation Forest anomaly scores"
)


# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------

def load_data():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Calibrated model not found: {MODEL_PATH}"
        )

    bundle = joblib.load(MODEL_PATH)

    model = bundle["pipeline"]
    feature_columns = bundle["feature_columns"]

    train_path = DATA_ROOT / "train" / "machine-1-1.txt"
    test_path = DATA_ROOT / "test" / "machine-1-1.txt"
    label_path = DATA_ROOT / "test_label" / "machine-1-1.txt"

    for path in (train_path, test_path, label_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Required dataset file not found: {path}"
            )

    train_data = np.loadtxt(
        train_path,
        delimiter=","
    )[:, feature_columns]

    test_data = np.loadtxt(
        test_path,
        delimiter=","
    )[:, feature_columns]

    test_labels = np.loadtxt(
        label_path,
        delimiter=","
    ).astype(int).reshape(-1)

    if len(test_data) != len(test_labels):
        raise ValueError(
            "Test observations and labels have different lengths."
        )

    split_index = int(len(train_data) * TRAINING_RATIO)

    training_data = train_data[:split_index]
    validation_data = train_data[split_index:]

    return (
        model,
        bundle,
        training_data,
        validation_data,
        test_data,
        test_labels,
    )


# ---------------------------------------------------------
# POINT-ADJUSTED PREDICTIONS
# ---------------------------------------------------------

def adjust_predictions(predictions, labels):
    """
    Reproduce the event-level point adjustment used by
    OmniAnomaly's evaluation implementation.

    This is reported separately from ordinary point-wise
    evaluation because it can increase measured recall.
    """

    predictions = np.asarray(
        predictions,
        dtype=int
    ).copy()

    labels = np.asarray(
        labels,
        dtype=int
    )

    adjusted = predictions.copy()

    anomaly_active = False

    for index in range(len(labels)):

        if labels[index] == 1:

            if predictions[index] == 1:
                anomaly_active = True

            if anomaly_active:
                adjusted[index] = 1

        else:
            anomaly_active = False

    return adjusted


# ---------------------------------------------------------
# METRIC CALCULATION
# ---------------------------------------------------------

def calculate_metrics(labels, predictions, anomaly_scores):

    labels = np.asarray(labels, dtype=int)
    predictions = np.asarray(predictions, dtype=int)

    anomaly_scores = np.asarray(
        anomaly_scores,
        dtype=float
    )

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    results = {
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),
        "precision": float(
            precision_score(
                labels,
                predictions,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                labels,
                predictions,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                labels,
                predictions,
                zero_division=0
            )
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "predicted_anomalies": int(
            predictions.sum()
        ),
    }

    # Higher values must represent greater anomaly intensity.
    anomaly_intensity = -anomaly_scores

    if len(np.unique(labels)) == 2:

        results["roc_auc"] = float(
            roc_auc_score(
                labels,
                anomaly_intensity
            )
        )

        results["pr_auc"] = float(
            average_precision_score(
                labels,
                anomaly_intensity
            )
        )

    return results


def evaluate_predictions(labels, predictions, anomaly_scores):

    point_metrics = calculate_metrics(
        labels,
        predictions,
        anomaly_scores
    )

    adjusted_predictions = adjust_predictions(
        predictions,
        labels
    )

    adjusted_metrics = calculate_metrics(
        labels,
        adjusted_predictions,
        anomaly_scores
    )

    return {
        "point_wise": point_metrics,
        "event_adjusted": {
            "precision": adjusted_metrics["precision"],
            "recall": adjusted_metrics["recall"],
            "f1": adjusted_metrics["f1"],
        }
    }


# ---------------------------------------------------------
# ORIGINAL SPOT / POT BASELINE
# ---------------------------------------------------------

def run_original_pot(
    training_scores,
    stream_scores,
    stream_name
):
    """
    Reproduces the thresholding behaviour in the original
    OmniAnomaly pot_eval() implementation.

    The original implementation uses:
        SPOT(q)
        initialize(level=0.98, min_extrema=True)
        run(dynamic=False)
        threshold = -mean(returned thresholds)
    """

    print(
        f"\nRunning original POT on {stream_name}..."
    )

    spot = SPOT(q=POT_Q)

    spot.fit(
        training_scores.copy(),
        stream_scores.copy()
    )

    spot.initialize(
        level=POT_LEVEL,
        min_extrema=True,
        verbose=False
    )

    run_results = spot.run(
        with_alarm=True,
        dynamic=False
    )

    thresholds = np.asarray(
        run_results["thresholds"],
        dtype=float
    )

    if len(thresholds) != len(stream_scores):
        raise ValueError(
            "POT returned an unexpected number of thresholds."
        )

    # Same threshold calculation as the original pot_eval().
    pot_threshold = -float(np.mean(thresholds))

    # Original decision function: lower means more anomalous.
    predictions = (
        stream_scores < pot_threshold
    ).astype(int)

    print(
        f"Original POT threshold: {pot_threshold:.8f}"
    )

    print(
        f"Original POT alarms: {predictions.sum()}"
    )

    return {
        "threshold": pot_threshold,
        "predictions": predictions,
        "thresholds": thresholds,
    }


# ---------------------------------------------------------
# DYNAMIC SPOT EXPERIMENT
# ---------------------------------------------------------

def run_dynamic_spot(
    training_scores,
    stream_scores,
    stream_name
):
    """
    Runs SPOT with dynamic threshold adaptation.

    SPOT uses min_extrema=True because Isolation Forest
    decision_function scores are lower for anomalies.

    The original SPOT implementation updates its threshold
    using observations that are not classified as alarms.
    """

    print(
        f"\nRunning dynamic SPOT on {stream_name}..."
    )

    spot = SPOT(q=POT_Q)

    spot.fit(
        training_scores.copy(),
        stream_scores.copy()
    )

    spot.initialize(
        level=POT_LEVEL,
        min_extrema=True,
        verbose=False
    )

    run_results = spot.run(
        with_alarm=True,
        dynamic=True
    )

    thresholds = np.asarray(
        run_results["thresholds"],
        dtype=float
    )

    if len(thresholds) != len(stream_scores):
        raise ValueError(
            "Dynamic SPOT returned an unexpected number of thresholds."
        )

    # The returned alarm indices correspond to positions
    # in the supplied stream.
    predictions = np.zeros(
        len(stream_scores),
        dtype=int
    )

    alarm_indices = np.asarray(
        run_results["alarms"],
        dtype=int
    )

    if len(alarm_indices):
        predictions[alarm_indices] = 1

    # Convert the internally negated SPOT thresholds
    # back to the original Isolation Forest score direction.
    original_direction_thresholds = -thresholds

    print(
        f"Dynamic SPOT alarms: {predictions.sum()}"
    )

    print(
        "Mean dynamic threshold: "
        f"{np.mean(original_direction_thresholds):.8f}"
    )

    return {
        "predictions": predictions,
        "thresholds": original_direction_thresholds,
        "alarm_indices": alarm_indices,
    }


# ---------------------------------------------------------
# PRINT RESULTS
# ---------------------------------------------------------

def print_metrics(name, results):

    metrics = results["point_wise"]

    print(f"\n{'=' * 55}")
    print(name)
    print(f"{'=' * 55}")

    print(
        f"Accuracy:  {metrics['accuracy']:.4f}"
    )

    print(
        f"Precision: {metrics['precision']:.4f}"
    )

    print(
        f"Recall:    {metrics['recall']:.4f}"
    )

    print(
        f"F1-score:  {metrics['f1']:.4f}"
    )

    print(
        f"ROC-AUC:   {metrics.get('roc_auc', float('nan')):.4f}"
    )

    print(
        f"PR-AUC:    {metrics.get('pr_auc', float('nan')):.4f}"
    )

    print(
        f"False positives: {metrics['false_positives']}"
    )

    print(
        f"False negatives: {metrics['false_negatives']}"
    )

    print(
        f"True positives:  {metrics['true_positives']}"
    )

    print(
        f"Predicted anomalies: {metrics['predicted_anomalies']}"
    )

    adjusted = results["event_adjusted"]

    print("\nEvent-adjusted metrics:")
    print(
        f"Precision: {adjusted['precision']:.4f}"
    )
    print(
        f"Recall:    {adjusted['recall']:.4f}"
    )
    print(
        f"F1-score:  {adjusted['f1']:.4f}"
    )


# ---------------------------------------------------------
# MAIN EXPERIMENT
# ---------------------------------------------------------

def main():

    warnings.filterwarnings(
        "ignore",
        category=RuntimeWarning
    )

    print("=" * 65)
    print("ISOLATION FOREST + POT / SPOT EXPERIMENT")
    print("=" * 65)

    (
        model,
        bundle,
        training_data,
        validation_data,
        test_data,
        test_labels,
    ) = load_data()

    print("\nDataset information")

    print(
        f"Training observations:   {len(training_data)}"
    )

    print(
        f"Validation observations: {len(validation_data)}"
    )

    print(
        f"Test observations:       {len(test_data)}"
    )

    print(
        f"Actual test anomalies:   {int(test_labels.sum())}"
    )

    # -----------------------------------------------------
    # GENERATE ISOLATION FOREST SCORES
    # -----------------------------------------------------

    print("\nGenerating Isolation Forest scores...")

    training_scores = model.decision_function(
        training_data
    )

    validation_scores = model.decision_function(
        validation_data
    )

    test_scores = model.decision_function(
        test_data
    )

    print("Anomaly score direction: lower = more anomalous")

    # -----------------------------------------------------
    # EXISTING PERCENTILE-CALIBRATED BASELINE
    # -----------------------------------------------------

    existing_threshold = float(
        bundle["anomaly_score_threshold"]
    )

    existing_predictions = (
        -test_scores >= existing_threshold
    ).astype(int)

    existing_results = evaluate_predictions(
        test_labels,
        existing_predictions,
        test_scores
    )

    print_metrics(
        "EXISTING PERCENTILE-CALIBRATED MODEL",
        existing_results
    )

    # -----------------------------------------------------
    # ORIGINAL POT: VALIDATION
    # -----------------------------------------------------

    original_validation = run_original_pot(
        training_scores,
        validation_scores,
        "VALIDATION"
    )

    # -----------------------------------------------------
    # ORIGINAL POT: TEST
    # -----------------------------------------------------

    original_test = run_original_pot(
        training_scores,
        test_scores,
        "TEST"
    )

    original_validation_results = evaluate_predictions(
        np.zeros(len(validation_scores), dtype=int),
        original_validation["predictions"],
        validation_scores
    )

    # Validation has no supplied point labels in this experiment.
    # Do not interpret its classification metrics.
    del original_validation_results

    original_test_results = evaluate_predictions(
        test_labels,
        original_test["predictions"],
        test_scores
    )

    print_metrics(
        "ORIGINAL POT - TEST",
        original_test_results
    )

    # -----------------------------------------------------
    # DYNAMIC SPOT: VALIDATION
    # -----------------------------------------------------

    dynamic_validation = run_dynamic_spot(
        training_scores,
        validation_scores,
        "VALIDATION"
    )

    # -----------------------------------------------------
    # DYNAMIC SPOT: TEST
    # -----------------------------------------------------

    dynamic_test = run_dynamic_spot(
        training_scores,
        test_scores,
        "TEST"
    )

    dynamic_test_results = evaluate_predictions(
        test_labels,
        dynamic_test["predictions"],
        test_scores
    )

    print_metrics(
        "DYNAMIC SPOT - TEST",
        dynamic_test_results
    )

    # -----------------------------------------------------
    # SAVE RESULTS
    # -----------------------------------------------------

    results = {
        "experiment": "Isolation Forest + POT/SPOT",
        "description": RANDOM_DESCRIPTION,
        "dataset": "SMD machine-1-1",
        "training_ratio": TRAINING_RATIO,
        "training_observations": len(training_data),
        "validation_observations": len(validation_data),
        "test_observations": len(test_data),
        "actual_test_anomalies": int(test_labels.sum()),
        "pot_parameters": {
            "q": POT_Q,
            "level": POT_LEVEL,
        },
        "existing_percentile_model": {
            "threshold": existing_threshold,
            "test_metrics": existing_results,
        },
        "original_pot": {
            "validation_threshold": original_validation["threshold"],
            "test_threshold": original_test["threshold"],
            "test_metrics": original_test_results,
        },
        "dynamic_spot": {
            "validation_mean_threshold": float(
                np.mean(dynamic_validation["thresholds"])
            ),
            "test_mean_threshold": float(
                np.mean(dynamic_test["thresholds"])
            ),
            "validation_alarm_count": int(
                len(dynamic_validation["alarm_indices"])
            ),
            "test_alarm_count": int(
                len(dynamic_test["alarm_indices"])
            ),
            "test_metrics": dynamic_test_results,
        },
        "evaluation_notes": [
            "The test labels are used only for final evaluation.",
            "ROC-AUC and PR-AUC use negative decision_function scores.",
            "Point-wise and event-adjusted metrics are reported separately.",
            "Validation and test streams are independently initialized "
            "from the same training scores.",
            "The original POT and dynamic SPOT results are experimental "
            "and are not automatically production-ready.",
        ],
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\n" + "=" * 65)
    print("EXPERIMENT COMPLETED")
    print("=" * 65)

    print(
        f"Results saved to: {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
