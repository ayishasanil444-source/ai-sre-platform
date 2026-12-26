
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

print("\nISOLATION FOREST MODEL LOADED")


# ==========================================
# 3. PREPARE TRAINING AND TEST DATA
# ==========================================

X = df[feature_columns].copy()

split_index = int(len(X) * 0.80)

X_train = X.iloc[:split_index]

X_test = X.iloc[split_index:]


# ==========================================
# 4. DETECT TEST ANOMALIES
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
# 5. CHECK WHETHER ANOMALIES EXIST
# ==========================================

print("\nANOMALY DETECTION RESULTS")
print("-------------------------")

print("Detected anomalies:", len(anomalies))

if anomalies.empty:

    print("No anomalies available for investigation.")

    raise SystemExit


# ==========================================
# 6. CALCULATE TRAINING STATISTICS
# ==========================================

training_mean = X_train.mean()

training_std = X_train.std()

print("\nTRAINING STATISTICS CALCULATED")


# ==========================================
# 7. FEATURE-LEVEL EXPLANATION
# ==========================================

def explain_anomaly(anomaly_row):

    explanation_data = []

    for feature in feature_columns:

        observed_value = anomaly_row[feature]

        mean_value = training_mean[feature]

        std_value = training_std[feature]

        # Avoid division by zero

        if std_value == 0:

            z_score = 0

        else:

            z_score = (
                observed_value - mean_value
            ) / std_value

        # Determine direction

        if observed_value > mean_value:

            direction = "Higher than normal"

        elif observed_value < mean_value:

            direction = "Lower than normal"

        else:

            direction = "Near training average"

        # Statistical investigation indicator

        if abs(z_score) >= 2:

            indicator = "Unusual"

        else:

            indicator = "Within expected range"

        explanation_data.append({

            "feature": feature,

            "observed_value": observed_value,

            "training_mean": mean_value,

            "z_score": z_score,

            "direction": direction,

            "indicator": indicator

        })

    explanation_df = pd.DataFrame(
        explanation_data
    )

    return explanation_df


# ==========================================
# 8. INVESTIGATE EACH DETECTED ANOMALY
# ==========================================

for index, anomaly in anomalies.iterrows():

    print("\n====================================")

    print("FEATURE-LEVEL ANOMALY EXPLANATION")

    print("====================================")

    print("\nTimestamp:")

    print(anomaly["timestamp"])

    print("\nIsolation Forest anomaly score:")

    print(round(anomaly["anomaly_score"], 6))

    explanation = explain_anomaly(anomaly)

    print("\nFEATURE COMPARISON")

    print("------------------")

    print(
        explanation.to_string(
            index=False,
            formatters={
                "observed_value": "{:.4f}".format,
                "training_mean": "{:.4f}".format,
                "z_score": "{:.4f}".format
            }
        )
    )

    # Display statistically unusual features

    unusual_features = explanation[
        explanation["indicator"] == "Unusual"
    ]

    print("\nMOST UNUSUAL FEATURE INDICATORS")

    print("-------------------------------")

    if unusual_features.empty:

        print("No features crossed the Z-score threshold.")

    else:

        print(
            unusual_features[
                [
                    "feature",
                    "z_score",
                    "direction"
                ]
            ].to_string(index=False)
        )


# ==========================================
# 9. COMPLETION
# ==========================================

print("\nFEATURE-LEVEL INVESTIGATION COMPLETED.")
