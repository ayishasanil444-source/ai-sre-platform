
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    PROJECT_ROOT / "ml" / "smd_pot_sensitivity_details.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "ml" / "smd_false_alert_analysis.csv"
)

df = pd.read_csv(INPUT_PATH)

# Reconstruct confusion-matrix counts from precision,
# recall, and the known number of actual anomalies.
#
# TP = recall * actual anomalies
# FN = actual anomalies - TP
# FP = TP * (1 / precision - 1)
#
# Counts are rounded because the CSV stores rounded
# floating-point metrics.

df["TP"] = (
    df["point_recall"] * df["actual_anomalies"]
).round().astype(int)

df["FN"] = (
    df["actual_anomalies"] - df["TP"]
)

df["FP"] = (
    df["TP"] * (1 / df["point_precision"] - 1)
).round().astype(int)

df["normal_observations"] = (
    df["point_accuracy"] * 0  # replaced below
).astype(int)

# Derive total observations using the fact that
# precision, recall and F1 do not provide TN.
# Load test lengths directly from the original SMD files.
DATA_ROOT = (
    PROJECT_ROOT
    / "OmniAnomaly-master"
    / "ServerMachineDataset"
    / "test"
)

test_lengths = {}

for file in DATA_ROOT.glob("machine-*.txt"):
    test_lengths[file.stem] = sum(
        1 for _ in open(file, "r", encoding="utf-8")
    )

df["total_observations"] = df["machine"].map(test_lengths)

df["normal_observations"] = (
    df["total_observations"] - df["actual_anomalies"]
)

df["TN"] = (
    df["normal_observations"] - df["FP"]
)

df["false_alert_rate"] = (
    df["FP"] / df["normal_observations"] * 100
)

df["alert_rate"] = (
    (df["TP"] + df["FP"])
    / df["total_observations"] * 100
)

# Aggregate results by POT q.
summary = (
    df.groupby("pot_q")
    .agg(
        machines=("machine", "nunique"),
        total_false_alerts=("FP", "sum"),
        total_true_alerts=("TP", "sum"),
        total_normal=("normal_observations", "sum"),
        total_observations=("total_observations", "sum"),
        mean_false_alert_rate=("false_alert_rate", "mean"),
        median_false_alert_rate=("false_alert_rate", "median"),
        mean_alert_rate=("alert_rate", "mean"),
        median_point_f1=("point_f1", "median"),
        mean_point_f1=("point_f1", "mean"),
        mean_event_f1=("event_f1", "mean"),
    )
    .reset_index()
)

summary["pooled_false_alert_rate"] = (
    summary["total_false_alerts"]
    / summary["total_normal"] * 100
)

summary["pooled_alert_rate"] = (
    (summary["total_false_alerts"] + summary["total_true_alerts"])
    / summary["total_observations"] * 100
)

# Save detailed results.
df.to_csv(OUTPUT_PATH, index=False)

print("\nFALSE-ALERT ANALYSIS")
print("=" * 75)

columns = [
    "pot_q",
    "total_false_alerts",
    "mean_false_alert_rate",
    "median_false_alert_rate",
    "pooled_false_alert_rate",
    "mean_alert_rate",
    "pooled_alert_rate",
    "mean_point_f1",
    "mean_event_f1",
]

print(
    summary[columns].round(4).to_string(index=False)
)

print("\nResults saved to:")
print(OUTPUT_PATH)

print("\nAnalysis completed.")
