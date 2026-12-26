
import psutil
import time
from datetime import datetime, timezone

from backend.database import SessionLocal
from backend.models import SystemMetric


def collect_system_metrics():
    """Collect real-time system performance metrics."""

    cpu_usage = psutil.cpu_percent(interval=1)

    memory = psutil.virtual_memory()
    memory_usage = memory.percent

    disk = psutil.disk_usage("/")
    disk_usage = disk.percent

    network = psutil.net_io_counters()

    metrics = {
        "timestamp": datetime.now(timezone.utc),
        "cpu_usage": cpu_usage,
        "memory_usage": memory_usage,
        "disk_usage": disk_usage,
        "bytes_sent": network.bytes_sent,
        "bytes_received": network.bytes_recv
    }

    return metrics


def save_metrics_to_database(metrics):
    """Save collected metrics into PostgreSQL."""

    db = SessionLocal()

    try:
        metric_record = SystemMetric(**metrics)

        db.add(metric_record)

        db.commit()

        db.refresh(metric_record)

        print(f"Saved metric record ID: {metric_record.id}")

    except Exception as error:

        db.rollback()

        print(f"Database error: {error}")

    finally:

        db.close()


if __name__ == "__main__":

    print("AI SRE SYSTEM MONITORING STARTED")
    print("Press Ctrl + C to stop monitoring.")
    print("------------------------------------")

    try:

        while True:

            system_metrics = collect_system_metrics()

            print("\nSYSTEM METRICS")
            print("--------------------")

            for metric, value in system_metrics.items():
                print(f"{metric}: {value}")

            save_metrics_to_database(system_metrics)

            time.sleep(5)

    except KeyboardInterrupt:

        print("\nMonitoring stopped.")
