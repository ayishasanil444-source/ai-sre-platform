
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import IsolationForest

# 1. Load prepared dataset
dataset_path = Path("data/system_metrics_features.csv")
df = pd.read_csv(dataset_path)

print("\nDATASET LOADED")
print("----------------")
print("Dataset shape:", df.shape)

# 2. Select features in the correct order
feature_columns = [
    "cpu_usage",
    "memory_usage",
    "network_sent_bytes_per_sec",
    "network_received_bytes_per_sec",
    "cpu_rolling_mean",
    "cpu_rolling_std",
    "cpu_rolling_max",
    "memory_rolling_mean"
]

X = df[feature_columns].copy()

# Validate dataset
if X.isnull().any().any():
    raise ValueError("Dataset contains missing feature values.")

if not X.map(lambda value: pd.notna(value) and abs(value) != float("inf")).all().all():
    raise ValueError("Dataset contains invalid numerical values.")

# 3. Chronological train-test split
split_index = int(len(X) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

print("\nTRAINING AND TESTING DATA")
print("-------------------------")
print("Training observations:", len(X_train))
print("Testing observations:", len(X_test))

# 4. Train Isolation Forest
model = IsolationForest(
    n_estimators=200,
    contamination=0.05,
    random_state=42,
    n_jobs=-1
)

print("\nTRAINING ISOLATION FOREST...")
model.fit(X_train)
print("MODEL TRAINING COMPLETED.")

# 5. Predictions
train_predictions = model.predict(X_train)
test_predictions = model.predict(X_test)

train_anomalies = (train_predictions == -1).sum()
test_anomalies = (test_predictions == -1).sum()

print("\nTRAINING RESULTS")
print("----------------")
print("Training observations:", len(X_train))
print("Detected training anomalies:", train_anomalies)
print(
    "Training anomaly percentage:",
    round(train_anomalies / len(X_train) * 100, 2),
    "%"
)

print("\nTESTING RESULTS")
print("----------------")
print("Testing observations:", len(X_test))
print("Detected testing anomalies:", test_anomalies)
print(
    "Testing anomaly percentage:",
    round(test_anomalies / len(X_test) * 100, 2),
    "%"
)

# 6. Generate test anomaly scores
test_scores = model.decision_function(X_test)

results = df.iloc[split_index:].copy()
results["anomaly_score"] = test_scores
results["prediction"] = test_predictions
results["status"] = results["prediction"].map({
    1: "Normal",
    -1: "Anomaly"
})

print("\nDETECTED TEST ANOMALIES")
print("-----------------------")

anomalies = results[results["prediction"] == -1]

if anomalies.empty:
    print("No anomalies detected.")
else:
    print(
        anomalies[
            [
                "timestamp",
                "cpu_usage",
                "memory_usage",
                "anomaly_score",
                "status"
            ]
        ].to_string(index=False)
    )

# 7. Calculate training baseline statistics
# These statistics will be used by the investigation API.
training_means = X_train.mean()
training_stds = X_train.std()

# 8. Save model and baseline statistics
model_directory = Path("ml")
model_directory.mkdir(parents=True, exist_ok=True)

model_path = model_directory / "system_metrics_isolation_forest.pkl"

model_bundle = {
    "model": model,
    "feature_columns": feature_columns,
    "training_means": training_means.to_dict(),
    "training_stds": training_stds.to_dict()
}

joblib.dump(model_bundle, model_path)

print("\nMODEL SAVED SUCCESSFULLY")
print(model_path.resolve())

print("\nTRAINING BASELINE STATISTICS")
print("----------------------------")
print("Training means:")
print(training_means)
print("\nTraining standard deviations:")
print(training_stds)

print("\nISOLATION FOREST TRAINING COMPLETED.")
