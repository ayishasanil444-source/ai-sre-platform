
from functools import lru_cache
from pathlib import Path
from threading import RLock
import json

import numpy as np
import torch
from transformers import PatchTSTForPrediction


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MACHINE_ID = "machine-1-1"
CONTEXT_LENGTH = 64
EXPECTED_FEATURES = 38
BATCH_SIZE = 64


def get_device():
    """Select the best available PyTorch device."""

    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


class PatchTSTService:
    """Loads and runs the trained PatchTST anomaly detector."""

    def __init__(self):
        self.model_directory = (
            PROJECT_ROOT
            / "ml"
            / "patchtst_models"
            / MACHINE_ID
        )

        self.device = get_device()
        self.lock = RLock()

        self.model = None
        self.mean = None
        self.std = None
        self.threshold = None

        self._load_artifacts()

    def _load_artifacts(self):
        """Load the trained model, scaler and threshold."""

        scaler_path = self.model_directory / "scaler.npz"
        results_path = (
            self.model_directory / "evaluation_results.json"
        )

        required_files = [
            self.model_directory / "config.json",
            self.model_directory / "model.safetensors",
            scaler_path,
            results_path,
        ]

        for path in required_files:
            if not path.exists():
                raise FileNotFoundError(
                    f"Required PatchTST artifact not found: {path}"
                )

        self.model = PatchTSTForPrediction.from_pretrained(
            str(self.model_directory)
        )

        self.model = self.model.to(self.device)
        self.model.eval()

        with np.load(scaler_path) as scaler:
            self.mean = scaler["mean"].astype(np.float32)
            self.std = scaler["std"].astype(np.float32)

        if self.mean.shape != (EXPECTED_FEATURES,):
            raise ValueError(
                "PatchTST scaler mean has an incorrect shape."
            )

        if self.std.shape != (EXPECTED_FEATURES,):
            raise ValueError(
                "PatchTST scaler standard deviation has "
                "an incorrect shape."
            )

        if not np.isfinite(self.mean).all():
            raise ValueError(
                "PatchTST scaler mean contains invalid values."
            )

        if (
            not np.isfinite(self.std).all()
            or np.any(self.std <= 0)
        ):
            raise ValueError(
                "PatchTST scaler standard deviation is invalid."
            )

        with open(
            results_path,
            "r",
            encoding="utf-8",
        ) as file:
            training_results = json.load(file)

        self.threshold = float(
            training_results["anomaly_threshold"]
        )

        if not np.isfinite(self.threshold):
            raise ValueError(
                "Saved PatchTST anomaly threshold is invalid."
            )

        if training_results.get("features") != EXPECTED_FEATURES:
            raise ValueError(
                "Saved PatchTST feature count is unexpected."
            )

        if training_results.get("context_length") != CONTEXT_LENGTH:
            raise ValueError(
                "Saved PatchTST context length is unexpected."
            )

        print("PatchTST model loaded successfully.")
        print("PatchTST device:", self.device)
        print("PatchTST threshold:", self.threshold)

    @staticmethod
    def validate_observations(observations):
        """Validate the incoming observation matrix."""

        data = np.asarray(
            observations,
            dtype=np.float32,
        )

        if data.ndim != 2:
            raise ValueError(
                "Input must be a 2D array with shape "
                "(observations, 38)."
            )

        if data.shape[1] != EXPECTED_FEATURES:
            raise ValueError(
                f"Expected {EXPECTED_FEATURES} features per "
                f"observation, received {data.shape[1]}."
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

    def predict(self, observations):
        """Calculate forecasting errors and anomaly predictions."""

        data = self.validate_observations(observations)

        normalized_data = (
            data - self.mean
        ) / self.std

        number_of_windows = (
            len(normalized_data) - CONTEXT_LENGTH
        )

        anomaly_scores = []

        # Protect model inference from simultaneous requests
        # using the same model instance.
        with self.lock:

            self.model.eval()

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
                        device=self.device,
                    )

                    actual_values = torch.tensor(
                        normalized_data[
                            CONTEXT_LENGTH + batch_start:
                            CONTEXT_LENGTH + batch_end
                        ],
                        dtype=torch.float32,
                        device=self.device,
                    ).unsqueeze(1)

                    output = self.model(
                        past_values=past_values
                    )

                    predicted_values = output.prediction_outputs

                    if predicted_values.shape != actual_values.shape:
                        raise RuntimeError(
                            "PatchTST prediction shape does not "
                            "match the expected target shape."
                        )

                    batch_scores = torch.mean(
                        (predicted_values - actual_values) ** 2,
                        dim=(1, 2),
                    )

                    anomaly_scores.extend(
                        batch_scores.cpu().numpy().tolist()
                    )

        anomaly_scores = np.asarray(
            anomaly_scores,
            dtype=np.float64,
        )

        predictions = anomaly_scores > self.threshold

        results = []

        for index, (score, prediction) in enumerate(
            zip(anomaly_scores, predictions)
        ):

            results.append({
                "time_index": index + CONTEXT_LENGTH,
                "anomaly_score": float(score),
                "threshold": float(self.threshold),
                "is_anomaly": bool(prediction),
                "prediction": (
                    "ANOMALY"
                    if prediction
                    else "NORMAL"
                ),
            })

        return {
            "machine_id": MACHINE_ID,
            "model": "PatchTST",
            "context_length": CONTEXT_LENGTH,
            "features": EXPECTED_FEATURES,
            "observations_received": len(data),
            "observations_predicted": len(results),
            "anomalies_detected": int(np.sum(predictions)),
            "normal_observations": int(
                len(predictions) - np.sum(predictions)
            ),
            "anomaly_threshold": float(self.threshold),
            "device": str(self.device),
            "predictions": results,
        }


@lru_cache(maxsize=1)
def get_patchtst_service():
    """Create and cache one PatchTST service instance."""

    return PatchTSTService()
