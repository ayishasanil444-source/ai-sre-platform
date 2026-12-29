
"""
PatchTST Cross-Machine Generalisation Evaluation

Uses the machine-1-1 trained model, scaler and threshold
to evaluate all 28 SMD test machines.

Loads model artifacts only once.
Does not modify the trained model.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from ml.patchtst_inference import (
    load_artifacts,
    calculate_anomaly_scores,
    CONTEXT_LENGTH,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIRECTORY = (
    PROJECT_ROOT
    / "OmniAnomaly-master"
    / "ServerMachineDataset"
)

TEST_DIRECTORY = DATA_DIRECTORY / "test"
LABEL_DIRECTORY = DATA_DIRECTORY / "test_label"

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "ml"
    / "patchtst_models"
    / "machine-1-1"
)

CSV_OUTPUT = OUTPUT_DIRECTORY / "all_machines_evaluation.csv"
JSON_OUTPUT = OUTPUT_DIRECTORY / "all_machines_evaluation.json"

EXPECTED_FEATURES = 38


def load_machine_data(machine_id):

    test_path = TEST_DIRECTORY / f"{machine_id}.txt"
    label_path = LABEL_DIRECTORY / f"{machine_id}.txt"

    if not test_path.exists():
        raise FileNotFoundError(test_path)

    if not label_path.exists():
        raise FileNotFoundError(label_path)

    observations = np.loadtxt(
        test_path,
        delimiter=",",
        dtype=np.float32,
    )

    labels = np.loadtxt(
        label_path,
        delimiter=",",
        dtype=np.int32,
    ).reshape(-1)

    if observations.ndim != 2:
        raise ValueError("Test observations must be two-dimensional.")

    if observations.shape[1] != EXPECTED_FEATURES:
        raise ValueError(
            f"Expected 38 features, got {observations.shape[1]}."
        )

    if len(observations) != len(labels):
        raise ValueError("Observation and label counts do not match.")

    if len(observations) <= CONTEXT_LENGTH:
        raise ValueError("Insufficient observations.")

    if not np.isfinite(observations).all():
        raise ValueError("Test observations contain invalid values.")

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must contain only 0 and 1.")

    return observations, labels


def evaluate_machine(
    machine_id,
    model,
    mean,
    std,
    threshold,
    device,
):

    observations, labels = load_machine_data(machine_id)

    normalized_data = (observations - mean) / std

    if not np.isfinite(normalized_data).all():
        raise ValueError("Normalized observations contain invalid values.")

    scores = calculate_anomaly_scores(
        model,
        normalized_data,
        device,
    )

    predictions = (scores > threshold).astype(np.int32)

    # The first 64 observations are context only.
    actual = labels[CONTEXT_LENGTH:]

    if len(actual) != len(predictions):
        raise ValueError("Prediction and label alignment failed.")

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predictions,
        labels=[0, 1],
    ).ravel()

    auc = (
        float(roc_auc_score(actual, scores))
        if len(np.unique(actual)) == 2
        else None
    )

    return {
        "machine_id": machine_id,
        "observations": int(len(observations)),
        "evaluated_observations": int(len(actual)),
        "actual_anomalies": int(np.sum(actual)),
        "predicted_anomalies": int(np.sum(predictions)),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "accuracy": float(
            accuracy_score(actual, predictions)
        ),
        "precision": float(
            precision_score(
                actual,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                actual,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                actual,
                predictions,
                zero_division=0,
            )
        ),
        "roc_auc": auc,
        "threshold": float(threshold),
        "status": "success",
    }


def main():

    print("=" * 65)
    print("PATCHTST CROSS-MACHINE EVALUATION")
    print("=" * 65)

    machine_files = sorted(
        TEST_DIRECTORY.glob("machine-*.txt")
    )

    if len(machine_files) != 28:
        raise RuntimeError(
            f"Expected 28 machines, found {len(machine_files)}."
        )

    print(f"\nFound {len(machine_files)} machines.")

    # Load the trained model and artifacts only once.
    model, mean, std, threshold, device = load_artifacts()

    results = []

    for index, test_file in enumerate(machine_files, start=1):

        machine_id = test_file.stem

        print(
            f"\n[{index}/28] Evaluating {machine_id}...",
            flush=True,
        )

        try:

            result = evaluate_machine(
                machine_id,
                model,
                mean,
                std,
                threshold,
                device,
            )

            results.append(result)

            print(
                f"F1: {result['f1']:.4f} | "
                f"Precision: {result['precision']:.4f} | "
                f"Recall: {result['recall']:.4f} | "
                f"FP: {result['false_positives']}"
            )

        except Exception as error:

            print(f"FAILED: {error}")

            results.append({
                "machine_id": machine_id,
                "status": "failed",
                "error": str(error),
            })

    successful = [
        result
        for result in results
        if result["status"] == "success"
    ]

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe = pd.DataFrame(results)

    dataframe.to_csv(
        CSV_OUTPUT,
        index=False,
    )

    summary = {
        "experiment": "PatchTST cross-machine generalisation",
        "model_trained_on": "machine-1-1",
        "machines_attempted": len(machine_files),
        "machines_successfully_evaluated": len(successful),
        "machines_failed": len(machine_files) - len(successful),
        "context_length": CONTEXT_LENGTH,
        "features": EXPECTED_FEATURES,
        "threshold": float(threshold),
        "device": str(device),
        "warning": (
            "The same machine-1-1 model, scaler and threshold "
            "were reused across all machines. This is not a "
            "28-model deployment."
        ),
    }

    if successful:

        for metric in [
            "accuracy",
            "precision",
            "recall",
            "f1",
        ]:

            values = [
                item[metric]
                for item in successful
            ]

            summary[f"mean_{metric}"] = float(
                np.mean(values)
            )

            summary[f"median_{metric}"] = float(
                np.median(values)
            )

        auc_values = [
            item["roc_auc"]
            for item in successful
            if item["roc_auc"] is not None
        ]

        summary["mean_roc_auc"] = (
            float(np.mean(auc_values))
            if auc_values
            else None
        )

        summary["total_false_positives"] = int(
            sum(
                item["false_positives"]
                for item in successful
            )
        )

        summary["total_false_negatives"] = int(
            sum(
                item["false_negatives"]
                for item in successful
            )
        )

    with open(
        JSON_OUTPUT,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            {
                "summary": summary,
                "machine_results": results,
            },
            file,
            indent=4,
        )

    print("\n" + "=" * 65)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 65)

    print(json.dumps(summary, indent=4))

    print("\nCSV:", CSV_OUTPUT)
    print("JSON:", JSON_OUTPUT)

    if len(successful) == 28:
        print("\nSUCCESS: All 28 machines evaluated.")
    else:
        print(
            f"\nWARNING: Only {len(successful)}/28 "
            "machines evaluated successfully."
        )


if __name__ == "__main__":
    main()

