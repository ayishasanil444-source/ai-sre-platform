
from datetime import datetime, timezone

from sqlalchemy import Column, Integer, String, Float, DateTime
from backend.database import Base


class Incident(Base):

    __tablename__ = "incidents"

    # Unique database ID
    id = Column(Integer, primary_key=True, index=True)

    # Human-readable incident reference
    incident_id = Column(
        String(50),
        unique=True,
        index=True,
        nullable=False
    )

    # ML model prediction score
    anomaly_score = Column(Float, nullable=False)

    # Incident severity
    severity = Column(String(20), nullable=False)

    # Incident status
    status = Column(
        String(20),
        default="open",
        nullable=False
    )

    # Date and time of incident creation
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )
