
import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.database import Base
from backend import models

from backend.metrics_recovery import restore_metrics_from_database

from backend.prometheus_metrics import (
    INVESTIGATIONS_TOTAL,
    INVESTIGATION_DURATION,
    ACTIVE_INVESTIGATIONS,
)


@pytest.fixture
def db_session():

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    TestingSessionLocal = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine,
    )

    Base.metadata.create_all(bind=engine)

    db = TestingSessionLocal()

    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def create_incident(db):

    incident = models.Incident(
        incident_id="INC-TEST-001",
        anomaly_score=0.95,
        severity="high",
        status="open",
    )

    db.add(incident)
    db.commit()
    db.refresh(incident)

    return incident


def create_investigation_run(
    db,
    incident_db_id,
    outcome,
    duration_seconds,
    error_message=None,
):

    run = models.InvestigationRun(
        incident_db_id=incident_db_id,
        outcome=outcome,
        duration_seconds=duration_seconds,
        error_message=error_message,
    )

    db.add(run)
    db.commit()

    return run


def test_restore_investigation_outcomes(db_session):

    incident = create_incident(db_session)

    create_investigation_run(
        db_session,
        incident.id,
        "success",
        12.5,
    )

    create_investigation_run(
        db_session,
        incident.id,
        "success",
        8.0,
    )

    create_investigation_run(
        db_session,
        incident.id,
        "failure",
        4.5,
        "RCA generation failed",
    )

    result = restore_metrics_from_database(db_session)

    assert result["investigation_runs"] == 3

    assert (
        INVESTIGATIONS_TOTAL.labels(outcome="success")
        ._value.get()
        == 2
    )

    assert (
        INVESTIGATIONS_TOTAL.labels(outcome="failure")
        ._value.get()
        == 1
    )


def test_restore_investigation_durations(db_session):

    incident = create_incident(db_session)

    create_investigation_run(
        db_session,
        incident.id,
        "success",
        12.5,
    )

    create_investigation_run(
        db_session,
        incident.id,
        "success",
        8.0,
    )

    create_investigation_run(
        db_session,
        incident.id,
        "failure",
        4.5,
        "RCA generation failed",
    )

    restore_metrics_from_database(db_session)

    samples = {
    sample.name: sample.value
    for metric in INVESTIGATION_DURATION.collect()
    for sample in metric.samples
}

    assert samples["ai_sre_investigation_duration_seconds_count"] == 3.

    assert INVESTIGATION_DURATION._sum.get() == pytest.approx(
        25.0
    )


def test_restore_active_investigations_as_zero(db_session):

    ACTIVE_INVESTIGATIONS.set(5)

    restore_metrics_from_database(db_session)

    assert ACTIVE_INVESTIGATIONS._value.get() == 0
