
import pandas as pd
import joblib
import json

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
# 2. LOAD TRAINED ISOLATION FOREST MODEL
# ==========================================

model_path = Path(
    "ml/system_metrics_isolation_forest.pkl"
)

saved_data = joblib.load(model_path)

model = saved_data["model"]

feature_columns = saved_data["feature_columns"]

print("\nISOLATION FOREST MODEL LOADED")


# ==========================================
# 3. PREPARE FEATURE DATA
# ==========================================

X = df[feature_columns].copy()


# ==========================================
# 4. CHRONOLOGICAL TRAIN-TEST SPLIT
# ==========================================

split_index = int(len(X) * 0.80)

X_train = X.iloc[:split_index]

X_test = X.iloc[split_index:]

print("\nDATA SPLIT")
print("----------")

print("Training records:", len(X_train))

print("Testing records:", len(X_test))


# ==========================================
# 5. DETECT ANOMALIES
# ==========================================

predictions = model.predict(X_test)

scores = model.decision_function(X_test)

results = df.iloc[split_index:].copy()

results["prediction"] = predictions

results["anomaly_score"] = scores

anomalies = results[
    results["prediction"] == -1
]

print("\nANOMALIES DETECTED:", len(anomalies))


# ==========================================
# 6. CALCULATE TRAINING STATISTICS
# ==========================================

training_mean = X_train.mean()

training_std = X_train.std()


# ==========================================
# 7. GENERATE FEATURE EXPLANATIONS
# ==========================================

def explain_features(anomaly):

    explanations = []

    for feature in feature_columns:

        observed_value = float(anomaly[feature])

        mean_value = float(training_mean[feature])

        std_value = float(training_std[feature])

        if std_value == 0:

            z_score = 0.0

        else:

            z_score = (
                observed_value - mean_value
            ) / std_value

        if observed_value > mean_value:

            direction = "Higher than training average"

        elif observed_value < mean_value:

            direction = "Lower than training average"

        else:

            direction = "Equal to training average"

        if abs(z_score) >= 2:

            indicator = "Unusual"

        else:

            indicator = "Within expected range"

        explanations.append({

            "feature": feature,

            "observed_value": round(
                observed_value, 4
            ),

            "training_mean": round(
                mean_value, 4
            ),

            "z_score": round(
                float(z_score), 4
            ),

            "direction": direction,

            "indicator": indicator

        })

    return explanations


# ==========================================
# 8. GENERATE INVESTIGATION SUMMARY
# ==========================================

def generate_summary(unusual_features):

    if not unusual_features:

        return (
            "The model detected an unusual observation, "
            "but no individual feature crossed the "
            "Z-score investigation threshold."
        )

    feature_names = [
        item["feature"]
        for item in unusual_features
    ]

    strongest_feature = max(
        unusual_features,
        key=lambda item: abs(item["z_score"])
    )

    summary = (
        "Statistically unusual feature values were "
        "identified in: "
        + ", ".join(feature_names)
        + ". The strongest deviation from the training "
        "mean was observed in "
        + strongest_feature["feature"]
        + ". Further investigation is required to "
        "establish the cause."
    )

    return summary


# ==========================================
# 9. GENERATE ANOMALY REPORTS
# ==========================================

anomaly_reports = []

for index, anomaly in anomalies.iterrows():

    explanations = explain_features(anomaly)

    unusual_features = [

        item for item in explanations

        if item["indicator"] == "Unusual"

    ]

    summary = generate_summary(
        unusual_features
    )

    report = {

        "record_index": int(index),

        "timestamp": str(anomaly["timestamp"]),

        "status": "anomaly",

        "anomaly_score": round(
            float(anomaly["anomaly_score"]), 6
        ),

        "feature_values": {

            feature: round(
                float(anomaly[feature]), 4
            )

            for feature in feature_columns

        },

        "feature_explanations": explanations,

        "unusual_features": unusual_features,

        "investigation_summary": summary

    }

    anomaly_reports.append(report)


# ==========================================
# 10. BUILD FINAL JSON REPORT
# ==========================================

final_report = {

    "project": "AI SRE Incident Resolution Platform",

    "model": "Isolation Forest",

    "dataset_records": int(len(df)),

    "training_records": int(len(X_train)),

    "testing_records": int(len(X_test)),

    "detected_anomalies": int(len(anomalies)),

    "anomalies": anomaly_reports

}


# ==========================================
# 11. SAVE JSON REPORT
# ==========================================

output_directory = Path("data")

output_directory.mkdir(
    parents=True,
    exist_ok=True
)

output_path = (
    output_directory / "anomaly_report.json"
)

with open(
    output_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        final_report,
        file,
        indent=4
    )


# ==========================================
# 12. DISPLAY RESULTS
# ==========================================

print("\nANOMALY REPORT")
print("--------------")

print(
    json.dumps(
        final_report,
        indent=4
    )
)

print("\nREPORT SAVED SUCCESSFULLY")

print(output_path.resolve())

print("\nANOMALY REPORT GENERATION COMPLETED.")
