from datetime import datetime, timezone

from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    DateTime,
    Text,
    ForeignKey,
    UniqueConstraint,
    JSON,
)

from backend.database import Base


# --------------------------------------------------
# 1. INCIDENT MODEL
# --------------------------------------------------

class Incident(Base):

    __tablename__ = "incidents"

    id = Column(Integer, primary_key=True, index=True)

    incident_id = Column(
        String(50),
        unique=True,
        index=True,
        nullable=False
    )

    anomaly_score = Column(Float, nullable=False)

    severity = Column(String(20), nullable=False)

    status = Column(
        String(20),
        default="open",
        nullable=False
    )

    machine_id = Column(
        String(50),
        nullable=True,
        index=True
    )

    resolution_notes = Column(Text, nullable=True)

    resolved_at = Column(
        DateTime(timezone=True),
        nullable=True
    )

    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )


# --------------------------------------------------
# 2. INCIDENT FEATURE MODEL
# --------------------------------------------------

class IncidentFeature(Base):

    __tablename__ = "incident_features"

    id = Column(Integer, primary_key=True, index=True)

    incident_id = Column(
        Integer,
        ForeignKey("incidents.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    feature = Column(Integer, nullable=False)

    feature_value = Column(Float, nullable=False)

    __table_args__ = (
        UniqueConstraint(
            "incident_id",
            "feature",
            name="uq_incident_feature"
        ),
    )


# --------------------------------------------------
# 3. HISTORICAL INVESTIGATION FEATURE MODEL
# --------------------------------------------------

class HistoricalInvestigationFeature(Base):

    __tablename__ = "historical_investigation_features"

    id = Column(Integer, primary_key=True, index=True)

    historical_incident_id = Column(
        String(50),
        nullable=False,
        index=True
    )

    feature = Column(Integer, nullable=False)

    training_mean = Column(Float, nullable=False)

    training_std = Column(Float, nullable=False)

    incident_mean = Column(Float, nullable=False)

    standardised_deviation = Column(Float, nullable=False)

    incident_start = Column(Integer, nullable=False)

    incident_end = Column(Integer, nullable=False)

    incident_duration = Column(Integer, nullable=False)

    __table_args__ = (
        UniqueConstraint(
            "historical_incident_id",
            "feature",
            name="uq_historical_incident_feature"
        ),
    )


# --------------------------------------------------
# 4. INCIDENT STATUS HISTORY MODEL
# --------------------------------------------------

class IncidentStatusHistory(Base):

    __tablename__ = "incident_status_history"

    id = Column(Integer, primary_key=True, index=True)

    incident_id = Column(
        Integer,
        ForeignKey("incidents.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    previous_status = Column(String(20), nullable=True)

    new_status = Column(String(20), nullable=False)

    change_notes = Column(Text, nullable=True)

    changed_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )


# --------------------------------------------------
# 5. SYSTEM MONITORING METRICS MODEL
# --------------------------------------------------

class SystemMetric(Base):

    __tablename__ = "system_metrics"

    id = Column(Integer, primary_key=True, index=True)

    timestamp = Column(DateTime(timezone=True), nullable=False)

    cpu_usage = Column(Float, nullable=False)

    memory_usage = Column(Float, nullable=False)

    disk_usage = Column(Float, nullable=False)

    bytes_sent = Column(Integer, nullable=False)

    bytes_received = Column(Integer, nullable=False)


# --------------------------------------------------
# 6. SMD OBSERVATION HISTORY MODEL
# --------------------------------------------------

class SMDObservation(Base):

    __tablename__ = "smd_observations"

    id = Column(Integer, primary_key=True, index=True)

    dataset_id = Column(
        String(50),
        nullable=False,
        index=True
    )

    machine_id = Column(
        String(50),
        nullable=False,
        index=True
    )

    observation_index = Column(
        Integer,
        nullable=False
    )

    features = Column(JSON, nullable=False)

    anomaly_score = Column(Float, nullable=False)

    pot_threshold = Column(Float, nullable=False)

    is_anomaly = Column(
        Integer,
        nullable=False,
        default=0
    )

    incident_db_id = Column(
        Integer,
        ForeignKey("incidents.id", ondelete="SET NULL"),
        nullable=True,
        index=True
    )

    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    __table_args__ = (
        UniqueConstraint(
            "dataset_id",
            "machine_id",
            "observation_index",
            name="uq_smd_dataset_machine_observation"
        ),
    )


# --------------------------------------------------
# 7. PERSISTENT INVESTIGATION RUN MODEL
# --------------------------------------------------

class InvestigationRun(Base):

    __tablename__ = "investigation_runs"

    id = Column(Integer, primary_key=True, index=True)

    incident_db_id = Column(
        Integer,
        ForeignKey("incidents.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    outcome = Column(
        String(20),
        nullable=False,
        index=True
    )

    duration_seconds = Column(
        Float,
        nullable=False
    )

    error_message = Column(
        Text,
        nullable=True
    )

    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True
    )
