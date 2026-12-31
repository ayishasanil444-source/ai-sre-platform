
from sqlalchemy.orm import Session

from backend import models


def persist_investigation_run(
    db: Session,
    incident_db_id: int,
    outcome: str,
    duration_seconds: float,
    error_message: str | None = None,
):
    """
    Persist one completed or failed investigation run.

    The record is committed independently so it remains available
    for Prometheus metric recovery after a backend restart.
    """

    investigation_run = models.InvestigationRun(
        incident_db_id=incident_db_id,
        outcome=outcome,
        duration_seconds=max(0.0, float(duration_seconds)),
        error_message=error_message,
    )

    try:
        db.add(investigation_run)
        db.commit()
        db.refresh(investigation_run)

        return investigation_run

    except Exception:
        db.rollback()
        raise
