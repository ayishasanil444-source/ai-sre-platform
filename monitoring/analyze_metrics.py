
import pandas as pd

from backend.database import SessionLocal
from backend.models import SystemMetric


# ==========================================
# 1. RETRIEVE SYSTEM METRICS FROM DATABASE
# ==========================================

def retrieve_metrics():

    db = SessionLocal()

    try:

        records = (
            db.query(SystemMetric)
            .order_by(SystemMetric.timestamp.asc())
            .all()
        )

        metrics_data = []

        for record in records:

            metrics_data.append({
                "timestamp": record.timestamp,
                "cpu_usage": record.cpu_usage,
                "memory_usage": record.memory_usage,
                "disk_usage": record.disk_usage,
                "bytes_sent": record.bytes_sent,
                "bytes_received": record.bytes_received
            })

        return pd.DataFrame(metrics_data)

    finally:

        db.close()


# ==========================================
# 2. NETWORK FEATURE ENGINEERING
# ==========================================

def engineer_network_features(df):

    df["elapsed_seconds"] = (
        df["timestamp"].diff().dt.total_seconds()
    )

    df["sent_bytes_diff"] = df["bytes_sent"].diff()

    df["received_bytes_diff"] = (
        df["bytes_received"].diff()
    )

    # Handle network counter resets

    df.loc[
        df["sent_bytes_diff"] < 0,
        "sent_bytes_diff"
    ] = float("nan")

    df.loc[
        df["received_bytes_diff"] < 0,
        "received_bytes_diff"
    ] = float("nan")

    valid_time = df["elapsed_seconds"] > 0

    # Network sending rate

    df["network_sent_bytes_per_sec"] = (
        df["sent_bytes_diff"].where(valid_time)
        / df["elapsed_seconds"].where(valid_time)
    )

    # Network receiving rate

    df["network_received_bytes_per_sec"] = (
        df["received_bytes_diff"].where(valid_time)
        / df["elapsed_seconds"].where(valid_time)
    )

    return df


# ==========================================
# 3. SAMPLING INTERVAL ANALYSIS
# ==========================================

def analyze_sampling_intervals(df):

    print("\nSAMPLING INTERVAL ANALYSIS")
    print("--------------------------")

    print("\nSampling interval statistics:")

    print(
        df["elapsed_seconds"].describe()
    )

    print("\nMost common sampling intervals:")

    print(
        df["elapsed_seconds"]
        .round(2)
        .value_counts()
        .head(10)
    )


# ==========================================
# 4. CPU STATISTICAL ANALYSIS
# ==========================================

def analyze_cpu_statistics(df):

    print("\nCPU STATISTICS")
    print("--------------")

    print(
        df["cpu_usage"].describe()
    )

    percentile_95 = (
        df["cpu_usage"].quantile(0.95)
    )

    print("\nCPU 95th percentile:")

    print(round(percentile_95, 2))


# ==========================================
# 5. ROLLING FEATURE ENGINEERING
# ==========================================

def engineer_rolling_features(df):

    # Use timestamp as the time index

    df = df.set_index("timestamp")

    # Create a 30-second rolling window

    rolling_cpu = df["cpu_usage"].rolling(
        window="30s",
        min_periods=1
    )

    rolling_memory = df["memory_usage"].rolling(
        window="30s",
        min_periods=1
    )

    # CPU rolling features

    df["cpu_rolling_mean"] = (
        rolling_cpu.mean()
    )

    df["cpu_rolling_std"] = (
        rolling_cpu.std()
    )

    df["cpu_rolling_max"] = (
        rolling_cpu.max()
    )

    # Memory rolling feature

    df["memory_rolling_mean"] = (
        rolling_memory.mean()
    )

    # Restore timestamp as a normal column

    df = df.reset_index()

    return df


# ==========================================
# 6. CPU SPIKE INVESTIGATION
# ==========================================

def investigate_cpu_spikes(df):

    spike_indices = (
        df["cpu_usage"]
        .nlargest(2)
        .index
    )

    print("\nCPU SPIKE TEMPORAL INVESTIGATION")
    print("--------------------------------")

    for index in spike_indices:

        start = max(0, index - 2)

        end = min(
            len(df),
            index + 3
        )

        print(f"\nCPU SPIKE AT ROW: {index}")

        surrounding_data = df.iloc[start:end]

        print(
            surrounding_data[
                [
                    "timestamp",
                    "cpu_usage",
                    "cpu_rolling_mean",
                    "cpu_rolling_std",
                    "cpu_rolling_max",
                    "memory_rolling_mean"
                ]
            ].to_string(index=False)
        )


# ==========================================
# 7. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    # Retrieve metrics

    df = retrieve_metrics()

    if df.empty:

        print("No system metrics found in database.")

    else:

        print("\nSYSTEM METRICS DATASET")
        print("---------------------")

        print("\nOriginal dataset shape:")

        print(df.shape)

        # Network feature engineering

        df = engineer_network_features(df)

        # Sampling interval analysis

        analyze_sampling_intervals(df)

        # CPU statistical analysis

        analyze_cpu_statistics(df)

        # Rolling feature engineering

        df = engineer_rolling_features(df)

        print("\nROLLING FEATURE RESULTS")
        print("-----------------------")

        print(
            df[
                [
                    "timestamp",
                    "cpu_usage",
                    "cpu_rolling_mean",
                    "cpu_rolling_std",
                    "cpu_rolling_max",
                    "memory_rolling_mean"
                ]
            ].tail(10).to_string(index=False)
        )

        # Investigate CPU spikes

        investigate_cpu_spikes(df)

        print("\nFINAL ENGINEERED DATASET SHAPE:")

        print(df.shape)

        print("\nMissing values in engineered features:")

        print(
            df[
                [
                    "cpu_rolling_mean",
                    "cpu_rolling_std",
                    "cpu_rolling_max",
                    "memory_rolling_mean",
                    "network_sent_bytes_per_sec",
                    "network_received_bytes_per_sec"
                ]
            ].isnull().sum()
        )

        print("\nFEATURE ENGINEERING COMPLETED.")
