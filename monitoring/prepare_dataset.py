
import pandas as pd
from pathlib import Path

from monitoring.analyze_metrics import (
    retrieve_metrics,
    engineer_network_features,
    engineer_rolling_features
)


# ==========================================
# 1. RETRIEVE SYSTEM METRICS
# ==========================================

df = retrieve_metrics()

if df.empty:

    print("No system metrics found in database.")

    raise SystemExit


print("\nORIGINAL DATASET")
print("----------------")

print("Shape:", df.shape)


# ==========================================
# 2. NETWORK FEATURE ENGINEERING
# ==========================================

df = engineer_network_features(df)


# ==========================================
# 3. ROLLING FEATURE ENGINEERING
# ==========================================

df = engineer_rolling_features(df)


# ==========================================
# 4. SELECT ML FEATURES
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


# Keep timestamp for tracking observations

selected_columns = ["timestamp"] + feature_columns

ml_df = df[selected_columns].copy()


# ==========================================
# 5. HANDLE MISSING VALUES
# ==========================================

print("\nMISSING VALUES BEFORE CLEANING")
print("------------------------------")

print(ml_df.isnull().sum())


# Remove observations where network rates
# cannot be calculated

ml_df = ml_df.dropna(
    subset=[
        "network_sent_bytes_per_sec",
        "network_received_bytes_per_sec"
    ]
)


# A single observation has no measurable
# sample standard deviation.
# Fill that value with zero.

ml_df["cpu_rolling_std"] = (
    ml_df["cpu_rolling_std"].fillna(0)
)


# ==========================================
# 6. VALIDATE DATASET
# ==========================================

print("\nMISSING VALUES AFTER CLEANING")
print("-----------------------------")

print(ml_df.isnull().sum())


print("\nCHECKING FOR INFINITE VALUES")
print("----------------------------")

print(
    ml_df[feature_columns]
    .isin([float("inf"), float("-inf")])
    .sum()
)


# ==========================================
# 7. FINAL FEATURE DATASET
# ==========================================

print("\nFINAL ML DATASET")
print("----------------")

print("Dataset shape:", ml_df.shape)

print("\nSelected features:")

print(feature_columns)

print("\nStatistical summary:")

print(
    ml_df[feature_columns].describe()
)


# ==========================================
# 8. SAVE DATASET
# ==========================================

output_directory = Path("data")

output_directory.mkdir(
    parents=True,
    exist_ok=True
)

output_path = (
    output_directory / "system_metrics_features.csv"
)

ml_df.to_csv(
    output_path,
    index=False
)


print("\nDATASET SAVED SUCCESSFULLY")

print(output_path.resolve())


print("\nML DATASET PREPARATION COMPLETED.")
