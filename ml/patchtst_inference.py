
"""
PatchTST Independent Inference Module

Loads a previously trained PatchTST model and its saved scaler.
Does not perform training or modify existing model artifacts.

Input:
    A NumPy array with shape (observations, 38).

Output:
    Forecasting errors and anomaly predictions for every
    observation after the first 64 context observations.
"""

from pathlib import Path
import json

import numpy as np
import torch

from transformers import PatchTSTForPrediction


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MACHINE = "machine-1-1"

MODEL_DIRECTORY = (
    PROJECT_ROOT
    / "ml"
    / "patchtst_models"
    / MACHINE
)

CONTEXT_LENGTH = 64
EXPECTED_FEATURES = 38
BATCH_SIZE = 64


# ============================================================
# 2. DEVICE SELECTION
# ============================================================

def get_device():

    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


# ============================================================
# 3. LOAD TRAINED MODEL AND SCALER
# ============================================================

def load_artifacts():

    model_path = MODEL_DIRECTORY
    scaler_path = MODEL_DIRECTORY / "scaler.npz"
    results_path = MODEL_DIRECTORY / "evaluation_results.json"

    required_files = [
        model_path / "config.json",
        model_path / "model.safetensors",
        scaler_path,
        results_path,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required model artifact not found: {path}"
            )

    device = get_device()

    print("\nLoading trained PatchTST model...")

    model = PatchTSTForPrediction.from_pretrained(
        str(model_path)
    )

    model = model.to(device)
    model.eval()

    print("Model loaded successfully.")

    print("\nLoading saved scaler...")

    with np.load(scaler_path) as scaler:

        mean = scaler["mean"].astype(np.float32)
        std = scaler["std"].astype(np.float32)

    if mean.shape != (EXPECTED_FEATURES,):
        raise ValueError("Scaler mean has an incorrect shape.")

    if std.shape != (EXPECTED_FEATURES,):
        raise ValueError("Scaler standard deviation has an incorrect shape.")

    if not np.isfinite(mean).all():
        raise ValueError("Scaler mean contains invalid values.")

    if not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Scaler standard deviation is invalid.")

    with open(
        results_path,
        "r",
        encoding="utf-8",
    ) as file:

        training_results = json.load(file)

    threshold = float(
        training_results["anomaly_threshold"]
    )

    if not np.isfinite(threshold):
        raise ValueError("Saved anomaly threshold is invalid.")

    if training_results.get("features") != EXPECTED_FEATURES:
        raise ValueError("Saved model feature count is unexpected.")

    if training_results.get("context_length") != CONTEXT_LENGTH:
        raise ValueError("Saved model context length is unexpected.")

    print("Scaler loaded successfully.")
    print("Device:", device)
    print("Anomaly threshold:", threshold)

    return model, mean, std, threshold, device


# ============================================================
# 4. VALIDATE INPUT DATA
# ============================================================

def validate_observations(observations):

    data = np.asarray(
        observations,
        dtype=np.float32,
    )

    if data.ndim != 2:
        raise ValueError(
            "Input must be a 2D array: "
            "(observations, features)."
        )

    if data.shape[1] != EXPECTED_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_FEATURES} features, "
            f"received {data.shape[1]}."
        )

    if len(data) <= CONTEXT_LENGTH:
        raise ValueError(
            f"At least {CONTEXT_LENGTH + 1} observations "
            "are required."
        )

    if not np.isfinite(data).all():
        raise ValueError(
            "Input contains NaN or infinite values."
        )

    return data


# ============================================================
# 5. GENERATE ANOMALY SCORES
# ============================================================

def calculate_anomaly_scores(
    model,
    normalized_data,
    device,
):

    scores = []

    number_of_windows = (
        len(normalized_data) - CONTEXT_LENGTH
    )

    model.eval()

    with torch.inference_mode():

        for batch_start in range(
            0,
            number_of_windows,
            BATCH_SIZE,
        ):

            batch_end = min(
                batch_start + BATCH_SIZE,
                number_of_windows,
            )

            # Each window contains the previous 64 observations.
            past_windows = np.stack([
                normalized_data[
                    index:index + CONTEXT_LENGTH
                ]
                for index in range(
                    batch_start,
                    batch_end,
                )
            ])

            past_values = torch.tensor(
                past_windows,
                dtype=torch.float32,
                device=device,
            )

            output = model(
                past_values=past_values
            )

            predictions = output.prediction_outputs

            # Forecasting error across all 38 features.
            # Higher MSE indicates more unusual behaviour.
            batch_scores = torch.mean(
                predictions - torch.tensor(
                    normalized_data[
                        CONTEXT_LENGTH + batch_start:
                        CONTEXT_LENGTH + batch_end
                    ],
                    dtype=torch.float32,
                    device=device,
                ).unsqueeze(1),
                dim=(1, 2),
            )

            # The expression above calculates mean error,
            # not squared error. Calculate the correct MSE.
            batch_scores = torch.mean(
                (
                    predictions
                    - torch.tensor(
                        normalized_data[
                            CONTEXT_LENGTH + batch_start:
                            CONTEXT_LENGTH + batch_end
                        ],
                        dtype=torch.float32,
                        device=device,
                    ).unsqueeze(1)
                ) ** 2,
                dim=(1, 2),
            )

            scores.extend(
                batch_scores.cpu().numpy().tolist()
            )

    return np.asarray(
        scores,
        dtype=np.float64,
    )


# ============================================================
# 6. PREDICT ANOMALIES
# ============================================================

def predict_anomalies(observations):

    data = validate_observations(observations)

    model, mean, std, threshold, device = load_artifacts()

    # Use exactly the normalization parameters from training.
    normalized_data = (data - mean) / std

    anomaly_scores = calculate_anomaly_scores(
        model,
        normalized_data,
        device,
    )

    predictions = (
        anomaly_scores > threshold
    ).astype(np.int64)

    results = []

    for index, (score, prediction) in enumerate(
        zip(anomaly_scores, predictions)
    ):

        results.append({
            "time_index": index + CONTEXT_LENGTH,
            "anomaly_score": float(score),
            "threshold": threshold,
            "is_anomaly": bool(prediction),
            "prediction": (
                "ANOMALY"
                if prediction == 1
                else "NORMAL"
            ),
        })

    return results


# ============================================================
# 7. INDEPENDENT INFERENCE VERIFICATION
# ============================================================

def main():

    test_path = (
        PROJECT_ROOT
        / "OmniAnomaly-master"
        / "ServerMachineDataset"
        / "test"
        / f"{MACHINE}.txt"
    )

    saved_predictions_path = (
        MODEL_DIRECTORY
        / "test_predictions.csv"
    )

    print("=" * 60)
    print("PATCHTST INDEPENDENT INFERENCE TEST")
    print("=" * 60)

    if not test_path.exists():
        raise FileNotFoundError(test_path)

    if not saved_predictions_path.exists():
        raise FileNotFoundError(saved_predictions_path)

    # Load test observations.
    test_data = np.loadtxt(
        test_path,
        delimiter=",",
        dtype=np.float32,
    )

    print("\nInput observations:", test_data.shape[0])
    print("Input features:", test_data.shape[1])

    # Load original predictions for comparison.
    import pandas as pd

    original_predictions = pd.read_csv(
        saved_predictions_path
    )

    # Run independent inference.
    results = predict_anomalies(test_data)

    new_scores = np.asarray([
        item["anomaly_score"]
        for item in results
    ])

    new_predictions = np.asarray([
        int(item["is_anomaly"])
        for item in results
    ])

    original_scores = original_predictions[
        "anomaly_score"
    ].to_numpy()

    original_labels = original_predictions[
        "predicted_label"
    ].to_numpy()

    if len(new_scores) != len(original_scores):
        raise RuntimeError(
            "Independent inference returned an unexpected "
            "number of predictions."
        )

    # Compare independent inference with saved training output.
    maximum_score_difference = float(
        np.max(
            np.abs(new_scores - original_scores)
        )
    )

    matching_predictions = int(
        np.sum(new_predictions == original_labels)
    )

    print("\nINFERENCE VERIFICATION")
    print("-" * 45)

    print("Independent predictions:", len(results))

    print(
        "Matching predicted labels:",
        f"{matching_predictions}/{len(results)}",
    )

    print(
        "Maximum score difference:",
        f"{maximum_score_difference:.10f}",
    )

    print(
        "Prediction agreement:",
        f"{matching_predictions / len(results) * 100:.4f}%",
    )

    print("\nFIRST FIVE PREDICTIONS")

    for item in results[:5]:
        print(item)

    print("\nINFERENCE COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
