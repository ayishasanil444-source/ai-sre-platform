
import pandas as pd
import joblib

from pathlib import Path


# ==========================================
# 1. LOAD DATASET
# ==========================================

dataset_path = Path(
    "data/system_metrics_features.csv"
)

df = pd.read_csv(dataset_path)

print("\nDATASET LOADED")
print("----------------")

print("Dataset shape:", df.shape)


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

model_path = Path(
    "ml/system_metrics_isolation_forest.pkl"
)

saved_data = joblib.load(model_path)

model = saved_data["model"]

feature_columns = saved_data["feature_columns"]

print("\nMODEL LOADED SUCCESSFULLY")


# ==========================================
# 3. SELECT MODEL FEATURES
# ==========================================

X = df[feature_columns].copy()


# ==========================================
# 4. RECREATE TRAIN-TEST SPLIT
# ==========================================

split_index = int(len(X) * 0.80)

X_train = X.iloc[:split_index]

X_test = X.iloc[split_index:]

print("\nDATA SPLIT")
print("----------")

print("Training observations:", len(X_train))

print("Testing observations:", len(X_test))


# ==========================================
# 5. DETECT TEST ANOMALIES
# ==========================================

predictions = model.predict(X_test)

scores = model.decision_function(X_test)

results = df.iloc[split_index:].copy()

results["prediction"] = predictions

results["anomaly_score"] = scores

anomalies = results[
    results["prediction"] == -1
]


# ==========================================
# 6. DISPLAY DETECTED ANOMALIES
# ==========================================

print("\nDETECTED TEST ANOMALIES")
print("-----------------------")

if anomalies.empty:

    print("No anomalies detected.")

    raise SystemExit


print(
    anomalies[
        [
            "timestamp",
            "cpu_usage",
            "memory_usage",
            "anomaly_score"
        ]
    ].to_string(index=False)
)


# ==========================================
# 7. SELECT FIRST DETECTED ANOMALY
# ==========================================

anomaly_index = anomalies.index[0]

anomaly = df.loc[anomaly_index]

print("\nANOMALY INVESTIGATION REPORT")
print("============================")

print("\nAnomaly timestamp:")

print(anomaly["timestamp"])


# ==========================================
# 8. DISPLAY ALL FEATURE VALUES
# ==========================================

print("\nANOMALY FEATURE VALUES")
print("----------------------")

for feature in feature_columns:

    print(
        f"{feature}: {anomaly[feature]:.4f}"
    )


# ==========================================
# 9. COMPARE WITH TRAINING DATA
# ==========================================

print("\nCOMPARISON WITH TRAINING DATA")
print("-----------------------------")

training_statistics = X_train.describe().T

for feature in feature_columns:

    anomaly_value = anomaly[feature]

    training_mean = X_train[feature].mean()

    training_std = X_train[feature].std()

    training_median = X_train[feature].median()

    print(f"\nFeature: {feature}")

    print(
        f"Anomaly value: {anomaly_value:.4f}"
    )

    print(
        f"Training mean: {training_mean:.4f}"
    )

    print(
        f"Training median: {training_median:.4f}"
    )

    print(
        f"Training standard deviation: {training_std:.4f}"
    )


# ==========================================
# 10. TEMPORAL INVESTIGATION
# ==========================================

print("\nSURROUNDING SYSTEM METRICS")
print("--------------------------")

start = max(0, anomaly_index - 2)

end = min(len(df), anomaly_index + 3)

surrounding_data = df.iloc[start:end].copy()

surrounding_data["prediction"] = "Normal"

for index in surrounding_data.index:

    if index in anomalies.index:

        surrounding_data.loc[
            index, "prediction"
        ] = "Anomaly"


print(
    surrounding_data[
        [
            "timestamp",
            "cpu_usage",
            "memory_usage",
            "network_sent_bytes_per_sec",
            "network_received_bytes_per_sec",
            "prediction"
        ]
    ].to_string(index=False)
)


# ==========================================
# 11. FINAL MODEL SCORE
# ==========================================

anomaly_score = model.decision_function(
    X.iloc[[anomaly_index]]
)[0]

print("\nANOMALY SCORE")
print("-------------")

print(round(anomaly_score, 6))

print("\nINVESTIGATION COMPLETED.")
