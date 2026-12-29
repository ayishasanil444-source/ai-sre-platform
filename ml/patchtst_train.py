
from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import PatchTSTConfig, PatchTSTForPrediction

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    PROJECT_ROOT
    / "OmniAnomaly-master"
    / "ServerMachineDataset"
)

MACHINE = "machine-1-1"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ml"
    / "patchtst_models"
    / MACHINE
)

CONTEXT_LENGTH = 64
PREDICTION_LENGTH = 1

PATCH_LENGTH = 8
PATCH_STRIDE = 8

BATCH_SIZE = 64
EPOCHS = 3
LEARNING_RATE = 0.0001

TRAIN_SPLIT = 0.80
TRAIN_WINDOW_STRIDE = 4

THRESHOLD_PERCENTILE = 99.0

SEED = 42


# ============================================================
# 2. REPRODUCIBILITY AND DEVICE
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print("=" * 60)
print("PATCHTST TIME-SERIES ANOMALY DETECTION")
print("=" * 60)

print("Machine:", MACHINE)
print("Device:", DEVICE)
print("PyTorch:", torch.__version__)


# ============================================================
# 3. LOAD DATA
# ============================================================

def load_dataset():
    train_path = DATASET_DIR / "train" / f"{MACHINE}.txt"
    test_path = DATASET_DIR / "test" / f"{MACHINE}.txt"
    label_path = DATASET_DIR / "test_label" / f"{MACHINE}.txt"

    for path in (train_path, test_path, label_path):
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")

    train = np.loadtxt(train_path, delimiter=",", dtype=np.float32)
    test = np.loadtxt(test_path, delimiter=",", dtype=np.float32)
    labels = np.loadtxt(label_path, delimiter=",", dtype=np.float32)

    if train.ndim != 2 or test.ndim != 2:
        raise ValueError("Training and test data must be two-dimensional.")

    if train.shape[1] != test.shape[1]:
        raise ValueError("Training and test feature counts do not match.")

    if len(test) != len(labels):
        raise ValueError("Test observations and labels do not match.")

    if not np.isfinite(train).all():
        raise ValueError("Training data contains NaN or infinite values.")

    if not np.isfinite(test).all():
        raise ValueError("Test data contains NaN or infinite values.")

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected binary anomaly labels: 0 and 1.")

    print("\nDATASET")
    print("Training shape:", train.shape)
    print("Test shape:", test.shape)
    print("Labels shape:", labels.shape)
    print("Anomalies in test:", int(labels.sum()))

    return train, test, labels.astype(np.int64)


# ============================================================
# 4. NORMALIZATION
# ============================================================

def normalize_data(train, test):
    split_index = int(len(train) * TRAIN_SPLIT)

    # Calculate statistics using only the training portion.
    mean = train[:split_index].mean(axis=0)
    std = train[:split_index].std(axis=0)

    # Prevent division by zero.
    std = np.where(std < 1e-8, 1.0, std)

    train_normalized = (train - mean) / std
    test_normalized = (test - mean) / std

    return train_normalized, test_normalized, mean, std, split_index


# ============================================================
# 5. CREATE TIME-SERIES WINDOWS
# ============================================================

class TimeSeriesWindowDataset(Dataset):

    def __init__(self, values, starts, context_length):
        self.values = torch.tensor(
            values,
            dtype=torch.float32
        )

        self.starts = list(starts)
        self.context_length = context_length

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]

        past = self.values[
            start:start + self.context_length
        ]

        future = self.values[
            start + self.context_length:
            start + self.context_length + PREDICTION_LENGTH
        ]

        return past, future


# ============================================================
# 6. CREATE PATCHTST MODEL
# ============================================================

def create_model(number_of_features):

    config = PatchTSTConfig(
        num_input_channels=number_of_features,
        num_targets=number_of_features,

        context_length=CONTEXT_LENGTH,
        prediction_length=PREDICTION_LENGTH,

        patch_length=PATCH_LENGTH,
        patch_stride=PATCH_STRIDE,

        num_hidden_layers=2,
        d_model=64,
        num_attention_heads=4,
        ffn_dim=128,

        scaling=None,
        loss="mse",
        dropout=0.0 if False else 0.0,
    )

    model = PatchTSTForPrediction(config)

    return model.to(DEVICE)


# ============================================================
# 7. TRAINING
# ============================================================

def train_model(model, train_loader):

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    model.train()

    for epoch in range(EPOCHS):

        total_loss = 0.0
        total_samples = 0

        for past, future in train_loader:

            past = past.to(DEVICE)
            future = future.to(DEVICE)

            optimizer.zero_grad()

            output = model(
                past_values=past,
                future_values=future
            )

            loss = output.loss

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Training produced a non-finite loss."
                )

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            batch_size = past.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

        average_loss = total_loss / total_samples

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"- Training loss: {average_loss:.6f}"
        )

    return model


# ============================================================
# 8. FORECASTING ERROR / ANOMALY SCORES
# ============================================================

def calculate_anomaly_scores(model, dataset):

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model.eval()

    scores = []

    with torch.inference_mode():

        for past, future in loader:

            past = past.to(DEVICE)
            future = future.to(DEVICE)

            output = model(
                past_values=past
            )

            predictions = output.prediction_outputs

            # Mean squared forecasting error across
            # all 38 server metrics.
            errors = torch.mean(
                (predictions - future) ** 2,
                dim=(1, 2)
            )

            scores.extend(
                errors.detach().cpu().numpy().tolist()
            )

    return np.asarray(scores, dtype=np.float64)


# ============================================================
# 9. MAIN EXPERIMENT
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train, test, labels = load_dataset()

    train_norm, test_norm, mean, std, split_index = (
        normalize_data(train, test)
    )

    number_of_features = train.shape[1]

    print("\nNORMALIZATION")
    print("Features:", number_of_features)
    print("Training split:", split_index)
    print("Context length:", CONTEXT_LENGTH)

    # Training windows: only the first 80% of training data.
    train_starts = range(
        0,
        split_index - CONTEXT_LENGTH,
        TRAIN_WINDOW_STRIDE
    )

    # Validation targets begin at the 80% split.
    validation_starts = range(
        split_index - CONTEXT_LENGTH,
        len(train_norm) - CONTEXT_LENGTH
    )

    # Test windows predict each observation after the
    # first 64 observations.
    test_starts = range(
        0,
        len(test_norm) - CONTEXT_LENGTH
    )

    train_dataset = TimeSeriesWindowDataset(
        train_norm[:split_index],
        train_starts,
        CONTEXT_LENGTH
    )

    validation_dataset = TimeSeriesWindowDataset(
        train_norm,
        validation_starts,
        CONTEXT_LENGTH
    )

    test_dataset = TimeSeriesWindowDataset(
        test_norm,
        test_starts,
        CONTEXT_LENGTH
    )

    print("\nWINDOWS")
    print("Training windows:", len(train_dataset))
    print("Validation windows:", len(validation_dataset))
    print("Test windows:", len(test_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    model = create_model(number_of_features)

    print("\nMODEL")
    print(model.__class__.__name__)
    print("Parameters:", sum(
        parameter.numel()
        for parameter in model.parameters()
    ))

    print("\nTRAINING STARTED")

    model = train_model(
        model,
        train_loader
    )

    # --------------------------------------------------------
    # VALIDATION: CALIBRATE THRESHOLD ON NORMAL TRAINING DATA
    # --------------------------------------------------------

    print("\nCALCULATING VALIDATION ERRORS")

    validation_scores = calculate_anomaly_scores(
        model,
        validation_dataset
    )

    threshold = float(
        np.percentile(
            validation_scores,
            THRESHOLD_PERCENTILE
        )
    )

    print(
        f"Anomaly threshold "
        f"({THRESHOLD_PERCENTILE}th percentile): {threshold:.6f}"
    )

    # --------------------------------------------------------
    # TEST EVALUATION
    # --------------------------------------------------------

    print("\nEVALUATING TEST DATA")

    test_scores = calculate_anomaly_scores(
        model,
        test_dataset
    )

    # A prediction corresponds to the observation at
    # index CONTEXT_LENGTH and onward.
    evaluation_labels = labels[CONTEXT_LENGTH:]

    if len(test_scores) != len(evaluation_labels):
        raise RuntimeError(
            "Test score and label lengths do not match."
        )

    predictions = (
        test_scores > threshold
    ).astype(np.int64)

    precision = precision_score(
        evaluation_labels,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        evaluation_labels,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        evaluation_labels,
        predictions,
        zero_division=0
    )

    accuracy = accuracy_score(
        evaluation_labels,
        predictions
    )

    matrix = confusion_matrix(
        evaluation_labels,
        predictions,
        labels=[0, 1]
    )

    try:
        auc = roc_auc_score(
            evaluation_labels,
            test_scores
        )
    except ValueError:
        auc = None

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    model.save_pretrained(OUTPUT_DIR)

    np.savez(
        OUTPUT_DIR / "scaler.npz",
        mean=mean,
        std=std
    )

    results = {
        "machine": MACHINE,
        "model": "PatchTSTForPrediction",
        "device": str(DEVICE),
        "features": int(number_of_features),
        "context_length": CONTEXT_LENGTH,
        "prediction_length": PREDICTION_LENGTH,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "anomaly_threshold": threshold,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(auc) if auc is not None else None,
        "confusion_matrix": matrix.tolist(),
        "validation_windows": len(validation_dataset),
        "test_windows": len(test_dataset),
        "evaluation_note": (
            "The threshold was calibrated using a held-out "
            "normal section of the training dataset. "
            "The test labels were used only for evaluation."
        )
    }

    with open(
        OUTPUT_DIR / "evaluation_results.json",
        "w"
    ) as file:
        json.dump(
            results,
            file,
            indent=4
        )

    predictions_df = pd.DataFrame({
        "time_index": np.arange(
            CONTEXT_LENGTH,
            len(test)
        ),
        "true_label": evaluation_labels,
        "anomaly_score": test_scores,
        "predicted_label": predictions
    })

    predictions_df.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False
    )

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("PATCHTST EVALUATION RESULTS")
    print("=" * 60)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    if auc is not None:
        print(f"ROC-AUC  : {auc:.4f}")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nSAVED ARTIFACTS")
    print("Model directory:", OUTPUT_DIR)
    print("Scaler:", OUTPUT_DIR / "scaler.npz")
    print("Results:", OUTPUT_DIR / "evaluation_results.json")
    print("Predictions:", OUTPUT_DIR / "test_predictions.csv")

    print("\nPATCHTST EXPERIMENT COMPLETED!")


if __name__ == "__main__":
    main()

