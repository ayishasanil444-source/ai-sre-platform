
from collections import Counter as PythonCounter

from sqlalchemy.orm import Session
from sqlalchemy import func

from backend import models

from backend.prometheus_metrics import (
    INCIDENTS_CREATED,
    ANOMALY_OBSERVATIONS,
    INCIDENT_STATUS_TRANSITIONS,
    INVESTIGATIONS_TOTAL,
    INVESTIGATION_DURATION,
    ACTIVE_INVESTIGATIONS,
)


def get_incident_source(incident):
    """
    Identify the incident source using persisted database fields.
    """

    if incident.machine_id is not None:
        return "smd_pot"

    if incident.incident_id.startswith("INC-"):
        return "smd_isolation_forest"

    if incident.incident_id.startswith("SYS-"):
        return "legacy_unknown"

    return "unknown"


def reset_investigation_duration_histogram():
    """
    Reset the unlabelled Prometheus histogram.

    Histogram.clear() does not reset an unlabelled histogram
    in the installed prometheus_client version.
    """

    for bucket in INVESTIGATION_DURATION._buckets:
        bucket.set(0)

    INVESTIGATION_DURATION._sum.set(0)


def restore_metrics_from_database(db: Session):
    """
    Reconstruct persistent Prometheus metrics from database records.
    """

    # ------------------------------------------
    # 1. READ INCIDENT RECORDS
    # ------------------------------------------

    incidents = db.query(models.Incident).all()

    incident_counts = PythonCounter()
    source_counts = PythonCounter()

    for incident in incidents:

        source = get_incident_source(incident)
        severity = (incident.severity or "unknown").lower()

        incident_counts[(source, severity)] += 1
        source_counts[source] += 1

    # ------------------------------------------
    # 2. READ SMD ANOMALY OBSERVATIONS
    # ------------------------------------------

    smd_anomaly_count = (
        db.query(
            func.coalesce(
                func.sum(models.SMDObservation.is_anomaly),
                0,
            )
        ).scalar()
    )

    smd_anomaly_count = int(smd_anomaly_count or 0)

    isolation_forest_anomaly_count = source_counts[
        "smd_isolation_forest"
    ]

    # ------------------------------------------
    # 3. READ INCIDENT STATUS TRANSITIONS
    # ------------------------------------------

    transition_rows = (
        db.query(
            models.IncidentStatusHistory.previous_status,
            models.IncidentStatusHistory.new_status,
            func.count(models.IncidentStatusHistory.id),
        )
        .group_by(
            models.IncidentStatusHistory.previous_status,
            models.IncidentStatusHistory.new_status,
        )
        .all()
    )

    # ------------------------------------------
    # 4. READ INVESTIGATION RUNS
    # ------------------------------------------

    investigation_runs = (
        db.query(models.InvestigationRun)
        .order_by(models.InvestigationRun.id)
        .all()
    )

    investigation_outcome_counts = PythonCounter()

    for run in investigation_runs:

        outcome = (run.outcome or "unknown").lower()
        investigation_outcome_counts[outcome] += 1

    # ------------------------------------------
    # 5. RESET EXISTING METRICS
    # ------------------------------------------

    INCIDENTS_CREATED.clear()
    ANOMALY_OBSERVATIONS.clear()
    INCIDENT_STATUS_TRANSITIONS.clear()

    INVESTIGATIONS_TOTAL.clear()

    reset_investigation_duration_histogram()

    ACTIVE_INVESTIGATIONS.set(0)

    # ------------------------------------------
    # 6. RESTORE INCIDENT COUNTERS
    # ------------------------------------------

    for (source, severity), count in incident_counts.items():

        INCIDENTS_CREATED.labels(
            source=source,
            severity=severity,
        ).inc(count)

    # ------------------------------------------
    # 7. RESTORE ANOMALY COUNTERS
    # ------------------------------------------

    if smd_anomaly_count > 0:

        ANOMALY_OBSERVATIONS.labels(
            source="smd_pot",
        ).inc(smd_anomaly_count)

    if isolation_forest_anomaly_count > 0:

        ANOMALY_OBSERVATIONS.labels(
            source="smd_isolation_forest",
        ).inc(isolation_forest_anomaly_count)

    # ------------------------------------------
    # 8. RESTORE STATUS TRANSITIONS
    # ------------------------------------------

    for previous_status, new_status, count in transition_rows:

        INCIDENT_STATUS_TRANSITIONS.labels(
            from_status=(
                previous_status.lower()
                if previous_status
                else "none"
            ),
            to_status=new_status.lower(),
        ).inc(int(count))

    # ------------------------------------------
    # 9. RESTORE INVESTIGATION OUTCOMES
    # ------------------------------------------

    for outcome, count in investigation_outcome_counts.items():

        INVESTIGATIONS_TOTAL.labels(
            outcome=outcome,
        ).inc(count)

    # ------------------------------------------
    # 10. RESTORE INVESTIGATION DURATIONS
    # ------------------------------------------

    for run in investigation_runs:

        INVESTIGATION_DURATION.observe(
            float(run.duration_seconds)
        )

    # ------------------------------------------
    # 11. RETURN RESTORATION SUMMARY
    # ------------------------------------------

    return {
        "total_incidents": len(incidents),
        "incident_groups": len(incident_counts),
        "smd_pot_anomalies": smd_anomaly_count,
        "isolation_forest_anomalies": (
            isolation_forest_anomaly_count
        ),
        "status_transition_groups": len(transition_rows),
        "investigation_runs": len(investigation_runs),
        "investigation_outcomes": dict(
            investigation_outcome_counts
        ),
    }
