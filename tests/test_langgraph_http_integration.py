
import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from fastapi.testclient import TestClient

import backend.main as main_module
import backend.investigation_graph as graph_module

from backend.main import app
from backend.database import Base, get_db
from backend import models


# ==========================================
# 1. TEST DATABASE
# ==========================================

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


# ==========================================
# 2. VALID MOCK RCA RESPONSE
# ==========================================

def valid_rca_response():

    return {
        "status": "success",
        "analysis": {
            "executive_summary": "CPU anomaly detected.",
            "incident_assessment": "High CPU utilization.",
            "root_cause_hypotheses": [
                "Possible resource pressure."
            ],
            "recommended_actions": [
                "Review CPU utilization."
            ],
            "additional_data_needed": [
                "Historical CPU metrics."
            ],
            "limitations": [
                "Test RCA response."
            ],
        },
    }


# ==========================================
# 3. TEST
# ==========================================

def test_real_langgraph_workflow_through_fastapi(monkeypatch):

    Base.metadata.create_all(bind=engine)

    previous_override = app.dependency_overrides.get(get_db)

    def override_get_db():

        db = TestingSessionLocal()

        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    try:

        # Create a real incident in the test database.
        db = TestingSessionLocal()

        try:

            incident = models.Incident(
                incident_id="SMD-HTTP-TEST-001",
                anomaly_score=0.95,
                severity="high",
                status="open",
            )

            db.add(incident)
            db.commit()
            db.refresh(incident)

            incident_db_id = incident.id

        finally:
            db.close()

        # Mock only the existing statistical investigation.
        def fake_investigation_loader(incident_db_id, db):

            return {
                "status": "success",
                "incident_id": "SMD-HTTP-TEST-001",
                "incident_db_id": incident_db_id,
                "severity": "high",
                "anomaly_score": 0.95,
                "unusual_features": [
                    {
                        "feature": "CPU",
                        "z_score": 3.5,
                    }
                ],
                "all_features": [],
                "investigation_note": "HTTP integration test.",
                "rag_context": {
                    "context": "Historical CPU anomaly."
                },
            }

        monkeypatch.setattr(
            main_module,
            "investigate_incident",
            fake_investigation_loader,
        )

        # Mock the LLM response, not the LangGraph workflow.
        monkeypatch.setattr(
            graph_module,
            "generate_llm_rca",
            lambda investigation: valid_rca_response(),
        )

        # Execute the actual FastAPI endpoint.
        with TestClient(app) as client:

            response = client.post(
                f"/incidents/{incident_db_id}/investigation-graph"
            )

        # ======================================
        # VALIDATE HTTP RESPONSE
        # ======================================

        assert response.status_code == 200

        result = response.json()

        assert result["status"] == "success"

        assert result["incident_id"] == "SMD-HTTP-TEST-001"

        assert result["workflow"] == (
            "langgraph_incident_investigation"
        )

        # ======================================
        # VALIDATE ALL FOUR LANGGRAPH NODES
        # ======================================

        assert result["completed_steps"] == [
            "incident_loaded",
            "evidence_prepared",
            "llm_rca_generated",
            "report_validated",
        ]

        # ======================================
        # VALIDATE INVESTIGATION EVIDENCE
        # ======================================

        assert result["evidence"]["severity"] == "high"

        assert result["rag_context"]["context"] == (
            "Historical CPU anomaly."
        )

        # ======================================
        # VALIDATE RCA
        # ======================================

        assert result["rca"]["status"] == "success"

        assert result["rca"]["analysis"]["executive_summary"] == (
            "CPU anomaly detected."
        )

        # ======================================
        # VALIDATE SAFETY
        # ======================================

        assert "does not execute remediation actions" in (
            result["safety_note"]
        )

    finally:

        if previous_override is None:
            app.dependency_overrides.pop(get_db, None)
        else:
            app.dependency_overrides[get_db] = previous_override

        Base.metadata.drop_all(bind=engine)

