
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import IsolationForest


# ==========================================
# 1. LOAD PREPARED DATASET
# ==========================================

dataset_path = Path("data/system_metrics_features.csv")

df = pd.read_csv(dataset_path)

print("\nDATASET LOADED")
print("----------------")

print("Dataset shape:", df.shape)


# ==========================================
# 2. SELECT FEATURES
# ==========================================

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


# ==========================================
# 3. CHRONOLOGICAL TRAIN-TEST SPLIT
# ==========================================

split_index = int(len(X) * 0.80)

X_train = X.iloc[:split_index]

X_test = X.iloc[split_index:]

print("\nTRAINING AND TESTING DATA")
print("-------------------------")

print("Training observations:", len(X_train))

print("Testing observations:", len(X_test))


# ==========================================
# 4. INITIALISE ISOLATION FOREST
# ==========================================

model = IsolationForest(

    n_estimators=200,

    contamination=0.05,

    random_state=42,

    n_jobs=-1

)


# ==========================================
# 5. TRAIN THE MODEL
# ==========================================

print("\nTRAINING ISOLATION FOREST...")

model.fit(X_train)

print("MODEL TRAINING COMPLETED.")


# ==========================================
# 6. PREDICT ANOMALIES
# ==========================================

train_predictions = model.predict(X_train)

test_predictions = model.predict(X_test)

# Isolation Forest:
#  1 = Normal
# -1 = Anomaly


train_anomalies = (train_predictions == -1).sum()

test_anomalies = (test_predictions == -1).sum()


# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

print("\nTRAINING RESULTS")
print("----------------")

print("Training observations:", len(X_train))

print("Detected training anomalies:", train_anomalies)

print("Training anomaly percentage:",
      round(train_anomalies / len(X_train) * 100, 2), "%")


print("\nTESTING RESULTS")
print("----------------")

print("Testing observations:", len(X_test))

print("Detected testing anomalies:", test_anomalies)

print("Testing anomaly percentage:",
      round(test_anomalies / len(X_test) * 100, 2), "%")


# ==========================================
# 8. GENERATE ANOMALY SCORES
# ==========================================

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

anomalies = results[
    results["prediction"] == -1
]

if anomalies.empty:

    print("No anomalies detected in the test dataset.")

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


# ==========================================
# 9. SAVE TRAINED MODEL
# ==========================================

model_directory = Path("ml")

model_directory.mkdir(
    parents=True,
    exist_ok=True
)

model_path = model_directory / "system_metrics_isolation_forest.pkl"

joblib.dump(

    {

        "model": model,

        "feature_columns": feature_columns

    },

    model_path

)


print("\nMODEL SAVED SUCCESSFULLY")

print(model_path.resolve())


# ==========================================
# 10. COMPLETION
# ==========================================

print("\nISOLATION FOREST TRAINING COMPLETED.")
