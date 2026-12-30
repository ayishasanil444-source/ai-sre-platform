"""Validate all machine-specific SMD POT model bundles against available datasets.

Run from the project root:
    python -m scripts.validate_smd_pot_models

This validates bundle integrity and reports point-wise test-set metrics. It does
not claim that event-adjusted metrics are real-time detection performance.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.smd_pot import (  # noqa: E402
    EXPECTED_FEATURE_COUNT,
    MODEL_DIRECTORY,
    calculate_anomaly_scores,
    load_smd_model,
    validate_machine_id,
)

DATA_ROOT = PROJECT_ROOT / "OmniAnomaly-master" / "ServerMachineDataset"
OUTPUT_PATH = PROJECT_ROOT / "ml" / "smd_pot_all_machines_evaluation.csv"
EXPECTED_MACHINE_COUNT = 28

# The same 30 columns used by the production prediction pipeline.
ORIGINAL_SMD_COLUMNS = [
    0, 1, 2, 3, 5, 6, 8, 9, 10, 11,
    12, 13, 14, 15, 18, 19, 20, 21, 22,
    23, 24, 25, 27, 29, 30, 31, 32, 33, 34, 35,
]


def load_matrix(path: Path) -> np.ndarray:
    values = np.loadtxt(path, delimiter=",")
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError(f"Invalid or non-finite matrix: {path}")
    return values


def calculate_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(
        labels, predictions, labels=[0, 1]
    ).ravel()
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "predicted_anomalies": int(predictions.sum()),
    }


def main() -> int:
    if not MODEL_DIRECTORY.exists():
        raise FileNotFoundError(f"Model directory not found: {MODEL_DIRECTORY}")

    model_files = sorted(MODEL_DIRECTORY.glob("machine-*.pkl"))
    if not model_files:
        raise RuntimeError(f"No machine-specific model bundles found in {MODEL_DIRECTORY}")

    results: list[dict] = []
    failures: list[tuple[str, str]] = []

    print(f"Found {len(model_files)} machine-specific model bundles.")
    if len(model_files) != EXPECTED_MACHINE_COUNT:
        print(
            f"WARNING: Expected {EXPECTED_MACHINE_COUNT} bundles, "
            f"but discovered {len(model_files)}."
        )
    print("Evaluating production POT bundles against each machine's labelled test set.\n")

    for model_path in model_files:
        machine_id = model_path.stem
        print(f"Validating {machine_id} ...")
        try:
            validate_machine_id(machine_id)
            bundle = load_smd_model(machine_id)
            pipeline = bundle["pipeline"]
            threshold = float(bundle["anomaly_score_threshold"])

            if pipeline.n_features_in_ != EXPECTED_FEATURE_COUNT:
                raise ValueError(
                    f"Expected {EXPECTED_FEATURE_COUNT} features; "
                    f"bundle has {pipeline.n_features_in_}."
                )

            test_path = DATA_ROOT / "test" / f"{machine_id}.txt"
            labels_path = DATA_ROOT / "test_label" / f"{machine_id}.txt"
            if not test_path.exists() or not labels_path.exists():
                raise FileNotFoundError("Matching test or test_label file is missing.")

            raw_test = load_matrix(test_path)
            if raw_test.shape[1] <= max(ORIGINAL_SMD_COLUMNS):
                raise ValueError(
                    f"Expected at least {max(ORIGINAL_SMD_COLUMNS) + 1} raw columns; "
                    f"found {raw_test.shape[1]}."
                )
            test_features = raw_test[:, ORIGINAL_SMD_COLUMNS]
            if test_features.shape[1] != EXPECTED_FEATURE_COUNT:
                raise ValueError("Production feature selection did not produce 30 columns.")

            labels = np.loadtxt(labels_path, delimiter=",").reshape(-1).astype(int)
            if len(labels) != len(test_features):
                raise ValueError(
                    f"Test/label length mismatch: {len(test_features)} vs {len(labels)}."
                )
            if not np.isin(labels, [0, 1]).all():
                raise ValueError("Labels must contain only 0 and 1.")
            if labels.sum() == 0:
                raise ValueError("Test labels contain no anomaly examples.")

            scores = calculate_anomaly_scores(test_features, bundle)
            predictions = (scores > threshold).astype(int)
            metrics = calculate_metrics(labels, predictions)

            results.append({
                "machine_id": machine_id,
                "test_observations": int(len(labels)),
                "actual_anomalies": int(labels.sum()),
                "threshold": threshold,
                **metrics,
            })
            print(
                f"  PASS | n={len(labels):,} | actual anomalies={int(labels.sum()):,} "
                f"| predicted={metrics['predicted_anomalies']:,} "
                f"| precision={metrics['precision']:.4f} "
                f"| recall={metrics['recall']:.4f} | F1={metrics['f1']:.4f}"
            )
        except Exception as exc:
            failures.append((machine_id, str(exc)))
            print(f"  FAIL | {exc}")

    if results:
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

        metric_names = ["accuracy", "precision", "recall", "f1"]
        print("\nMACRO-AVERAGED POINT-WISE METRICS")
        for name in metric_names:
            print(f"{name}: {np.mean([row[name] for row in results]):.4f}")

        total_tp = sum(row["tp"] for row in results)
        total_fp = sum(row["fp"] for row in results)
        total_fn = sum(row["fn"] for row in results)
        pooled_precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
        pooled_recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
        pooled_f1 = (
            2 * pooled_precision * pooled_recall / (pooled_precision + pooled_recall)
            if pooled_precision + pooled_recall else 0.0
        )
        print("\nPOOLED POINT-WISE METRICS")
        print(f"precision: {pooled_precision:.4f}")
        print(f"recall: {pooled_recall:.4f}")
        print(f"f1: {pooled_f1:.4f}")
        print(f"\nResults CSV: {OUTPUT_PATH}")

    print(f"\nModel bundles discovered: {len(model_files)}")
    print(f"Machines evaluated successfully: {len(results)}")
    print(f"Machines failed validation: {len(failures)}")
    if failures:
        for machine_id, reason in failures:
            print(f"- {machine_id}: {reason}")
        return 1

    if len(results) != len(model_files):
        print("ERROR: Not every discovered model was evaluated.")
        return 1
    if len(results) != EXPECTED_MACHINE_COUNT:
        print(f"ERROR: Expected {EXPECTED_MACHINE_COUNT} successful machine evaluations.")
        return 1

    print("\nALL DISCOVERED MACHINE-SPECIFIC POT MODELS VALIDATED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
