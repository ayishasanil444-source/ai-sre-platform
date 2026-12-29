
from datetime import datetime, timedelta, timezone
from typing import Any

from fastmcp import FastMCP
from sqlalchemy.orm import Session

from backend import models
from backend.database import SessionLocal


# --------------------------------------------------
# 1. INITIALISE MCP SERVER
# --------------------------------------------------

mcp = FastMCP(
    name="AI SRE Incident Investigation MCP Server"
)


# --------------------------------------------------
# 2. DATABASE SESSION HELPER
# --------------------------------------------------

def get_database_session() -> Session:
    """Create a new SQLAlchemy database session."""
    return SessionLocal()


def normalise_datetime(value: datetime | None) -> datetime | None:
    """
    Convert a datetime into a timezone-aware UTC datetime.

    Some database configurations return naive datetime
    objects even when the model uses timezone=True.
    """
    if value is None:
        return None

    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)

    return value.astimezone(timezone.utc)


def serialize_datetime(value: datetime | None) -> str | None:
    """Convert datetime objects into JSON-compatible ISO strings."""

    normalised = normalise_datetime(value)

    if normalised is None:
        return None

    return normalised.isoformat()


# --------------------------------------------------
# 3. TOOL: GET INCIDENT DETAILS
# --------------------------------------------------

@mcp.tool
def get_incident_details(incident_db_id: int) -> dict[str, Any]:
    """
    Retrieve the basic details of an incident.

    Input:
        incident_db_id: Internal database ID of the incident.

    Returns:
        Incident ID, severity, status, anomaly score,
        machine ID, creation time and resolution details.
    """

    if incident_db_id <= 0:
        return {
            "success": False,
            "error": "Incident database ID must be positive."
        }

    db = get_database_session()

    try:
        incident = (
            db.query(models.Incident)
            .filter(models.Incident.id == incident_db_id)
            .first()
        )

        if incident is None:
            return {
                "success": False,
                "error": "Incident not found.",
                "incident_db_id": incident_db_id
            }

        return {
            "success": True,
            "incident": {
                "incident_db_id": incident.id,
                "incident_id": incident.incident_id,
                "severity": incident.severity,
                "status": incident.status,
                "anomaly_score": incident.anomaly_score,
                "machine_id": incident.machine_id,
                "resolution_notes": incident.resolution_notes,
                "created_at": serialize_datetime(
                    incident.created_at
                ),
                "resolved_at": serialize_datetime(
                    incident.resolved_at
                )
            }
        }

    except Exception:
        return {
            "success": False,
            "error": "Unable to retrieve incident details."
        }

    finally:
        db.close()


# --------------------------------------------------
# 4. TOOL: GET INCIDENT FEATURES
# --------------------------------------------------

@mcp.tool
def get_incident_features(incident_db_id: int) -> dict[str, Any]:
    """
    Retrieve stored anomaly feature values for an incident.

    Features are ordered by their feature index.
    """

    if incident_db_id <= 0:
        return {
            "success": False,
            "error": "Incident database ID must be positive."
        }

    db = get_database_session()

    try:
        incident = (
            db.query(models.Incident)
            .filter(models.Incident.id == incident_db_id)
            .first()
        )

        if incident is None:
            return {
                "success": False,
                "error": "Incident not found.",
                "incident_db_id": incident_db_id
            }

        features = (
            db.query(models.IncidentFeature)
            .filter(
                models.IncidentFeature.incident_id
                == incident_db_id
            )
            .order_by(models.IncidentFeature.feature.asc())
            .all()
        )

        return {
            "success": True,
            "incident_id": incident.incident_id,
            "feature_count": len(features),
            "features": [
                {
                    "feature_index": feature.feature,
                    "feature_value": feature.feature_value
                }
                for feature in features
            ]
        }

    except Exception:
        return {
            "success": False,
            "error": "Unable to retrieve incident features."
        }

    finally:
        db.close()


# --------------------------------------------------
# 5. TOOL: GET TIME-AWARE SYSTEM METRICS
# --------------------------------------------------

@mcp.tool
def get_system_metrics(
    incident_db_id: int,
    before_minutes: int = 15,
    after_minutes: int = 5
) -> dict[str, Any]:
    """
    Retrieve system metrics around a specific incident.

    The SystemMetric database model does not contain a machine_id
    column. Therefore, these observations are system-wide and
    cannot be attributed to the incident's individual machine.

    Inputs:
        incident_db_id:
            Internal database ID of the incident.

        before_minutes:
            Number of minutes before incident creation to inspect.
            Allowed range: 1 to 1440.

        after_minutes:
            Number of minutes after incident creation to inspect.
            Allowed range: 0 to 60.

    Returns:
        Metrics within the requested time window, their temporal
        relationship to the incident, and explicit scope limitations.
    """

    if incident_db_id <= 0:
        return {
            "success": False,
            "error": "Incident database ID must be positive."
        }

    if not 1 <= before_minutes <= 1440:
        return {
            "success": False,
            "error": (
                "before_minutes must be between 1 and 1440."
            )
        }

    if not 0 <= after_minutes <= 60:
        return {
            "success": False,
            "error": (
                "after_minutes must be between 0 and 60."
            )
        }

    db = get_database_session()

    try:
        # ------------------------------------------
        # Retrieve the incident
        # ------------------------------------------

        incident = (
            db.query(models.Incident)
            .filter(models.Incident.id == incident_db_id)
            .first()
        )

        if incident is None:
            return {
                "success": False,
                "error": "Incident not found.",
                "incident_db_id": incident_db_id
            }

        incident_timestamp = normalise_datetime(
            incident.created_at
        )

        if incident_timestamp is None:
            return {
                "success": False,
                "error": (
                    "Incident creation timestamp is unavailable."
                )
            }

        # ------------------------------------------
        # Calculate the time window
        # ------------------------------------------

        window_start = (
            incident_timestamp
            - timedelta(minutes=before_minutes)
        )

        window_end = (
            incident_timestamp
            + timedelta(minutes=after_minutes)
        )

        # ------------------------------------------
        # Retrieve only metrics in this time window
        # ------------------------------------------

        metrics = (
            db.query(models.SystemMetric)
            .filter(
                models.SystemMetric.timestamp >= window_start,
                models.SystemMetric.timestamp <= window_end
            )
            .order_by(models.SystemMetric.timestamp.asc())
            .all()
        )

        # ------------------------------------------
        # Prepare metric observations
        # ------------------------------------------

        observations = []

        for metric in metrics:

            metric_timestamp = normalise_datetime(
                metric.timestamp
            )

            if metric_timestamp is None:
                continue

            if metric_timestamp < incident_timestamp:
                temporal_relationship = "before_incident"

            elif metric_timestamp > incident_timestamp:
                temporal_relationship = "after_incident"

            else:
                temporal_relationship = "same_timestamp_as_incident"

            observations.append({
                "timestamp": metric_timestamp.isoformat(),
                "temporal_relationship": temporal_relationship,
                "cpu_usage": metric.cpu_usage,
                "memory_usage": metric.memory_usage,
                "disk_usage": metric.disk_usage,
                "bytes_sent": metric.bytes_sent,
                "bytes_received": metric.bytes_received
            })

        # ------------------------------------------
        # Summarise temporal coverage
        # ------------------------------------------

        before_count = sum(
            1 for item in observations
            if item["temporal_relationship"] == "before_incident"
        )

        after_count = sum(
            1 for item in observations
            if item["temporal_relationship"] == "after_incident"
        )

        same_timestamp_count = sum(
            1 for item in observations
            if (
                item["temporal_relationship"]
                == "same_timestamp_as_incident"
            )
        )

        if not observations:
            evidence_status = "no_metrics_in_requested_window"
            historical_context_only = False

        elif after_count == 0 and same_timestamp_count == 0:
            evidence_status = "pre_incident_context_only"
            historical_context_only = True

        elif before_count == 0:
            evidence_status = "post_incident_observations_only"
            historical_context_only = False

        else:
            evidence_status = "pre_and_post_incident_observations"
            historical_context_only = False

        # ------------------------------------------
        # Return structured evidence
        # ------------------------------------------

        return {
            "success": True,

            "incident": {
                "incident_db_id": incident.id,
                "incident_id": incident.incident_id,
                "machine_id": incident.machine_id,
                "created_at": incident_timestamp.isoformat()
            },

            "requested_time_window": {
                "start": window_start.isoformat(),
                "end": window_end.isoformat(),
                "before_minutes": before_minutes,
                "after_minutes": after_minutes
            },

            "metric_scope": {
                "machine_specific": False,
                "machine_id_filter_applied": False,
                "scope": "system_wide_unattributed",
                "limitation": (
                    "The SystemMetric model has no machine_id column. "
                    "These observations cannot be attributed to the "
                    "incident's machine."
                )
            },

            "evidence_status": evidence_status,
            "historical_context_only": historical_context_only,

            "observation_summary": {
                "total_observations": len(observations),
                "before_incident": before_count,
                "after_incident": after_count,
                "same_timestamp_as_incident": same_timestamp_count
            },

            "metrics": observations,

            "interpretation_limitations": [
                (
                    "Metrics are selected by timestamp, not by "
                    "machine identity."
                ),
                (
                    "No CPU, memory or disk normality thresholds "
                    "are defined by this tool."
                ),
                (
                    "The observations do not independently establish "
                    "the cause of the incident."
                ),
                (
                    "Observations before incident creation are "
                    "pre-incident context, not measurements taken "
                    "at the exact incident creation time."
                )
            ]
        }

    except Exception:
        return {
            "success": False,
            "error": "Unable to retrieve time-aware system metrics.",
            "incident_db_id": incident_db_id
        }

    finally:
        db.close()


# --------------------------------------------------
# 6. START MCP SERVER
# --------------------------------------------------

if __name__ == "__main__":
    print("Starting AI SRE MCP Server...")

    mcp.run(transport="stdio")
