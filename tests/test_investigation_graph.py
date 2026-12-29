
import pytest

import backend.investigation_graph as graph_module


def fake_investigation_loader(incident_db_id, db):
    """Return a sample investigation without database access."""
    return {
        "status": "success",
        "incident_id": "TEST-INCIDENT-001",
        "incident_db_id": incident_db_id,
        "severity": "high",
        "anomaly_score": 0.95,
        "unusual_features": [
            {"feature": "CPU", "z_score": 3.5}
        ],
        "all_features": [],
        "investigation_note": "Test investigation",
        "rag_context": {
            "context": "Sample historical incident context"
        },
    }


def valid_rca_response():
    """Return a structurally valid mock RCA report."""
    return {
        "status": "success",
        "analysis": {
            "executive_summary": "A test anomaly was detected.",
            "incident_assessment": "The incident requires investigation.",
            "root_cause_hypotheses": [
                "Possible CPU resource pressure."
            ],
            "recommended_actions": [
                "Review CPU metrics."
            ],
            "additional_data_needed": [
                "Historical CPU utilization."
            ],
            "limitations": [
                "This is a mock test report."
            ],
        },
    }


def test_successful_investigation_workflow(monkeypatch):
    """All four LangGraph steps should complete successfully."""

    monkeypatch.setattr(
        graph_module,
        "generate_llm_rca",
        lambda investigation: valid_rca_response(),
    )

    result = graph_module.run_investigation_graph(
        101, None, fake_investigation_loader
    )

    assert result["status"] == "success"
    assert result["incident_id"] == "TEST-INCIDENT-001"

    assert result["completed_steps"] == [
        "incident_loaded",
        "evidence_prepared",
        "llm_rca_generated",
        "report_validated",
    ]

    assert result["rca"]["status"] == "success"
    assert result["evidence"]["severity"] == "high"
    assert result["rag_context"]["context"] == (
        "Sample historical incident context"
    )

    assert "does not execute remediation actions" in (
        result["safety_note"]
    )


def test_incident_loading_failure(monkeypatch):
    """Workflow should stop when incident loading fails."""

    def failing_loader(incident_db_id, db):
        raise ValueError("Test database error")

    monkeypatch.setattr(
        graph_module,
        "generate_llm_rca",
        lambda investigation: pytest.fail("RCA should not execute"),
    )

    result = graph_module.run_investigation_graph(
        102, None, failing_loader
    )

    assert result["status"] == "error"
    assert "Incident loading failed" in result["error"]
    assert result["completed_steps"] == []


def test_llm_rca_failure(monkeypatch):
    """Workflow should stop when LLM RCA returns an error."""

    monkeypatch.setattr(
        graph_module,
        "generate_llm_rca",
        lambda investigation: {
            "status": "error",
            "message": "Mock LLM failure",
        },
    )

    result = graph_module.run_investigation_graph(
        103, None, fake_investigation_loader
    )

    assert result["status"] == "error"
    assert "LLM RCA generation failed" in result["error"]

    assert result["completed_steps"] == [
        "incident_loaded",
        "evidence_prepared",
    ]


def test_invalid_rca_report(monkeypatch):
    """Workflow should reject reports with missing fields."""

    monkeypatch.setattr(
        graph_module,
        "generate_llm_rca",
        lambda investigation: {
            "status": "success",
            "analysis": {
                "executive_summary": "Incomplete report."
            },
        },
    )

    result = graph_module.run_investigation_graph(
        104, None, fake_investigation_loader
    )

    assert result["status"] == "error"
    assert "RCA report validation failed" in result["error"]
    assert "Missing required report field" in result["error"]

    assert result["completed_steps"] == [
        "incident_loaded",
        "evidence_prepared",
        "llm_rca_generated",
    ]


def test_invalid_investigation_response(monkeypatch):
    """Loader must return a dictionary."""

    def invalid_loader(incident_db_id, db):
        return ["invalid", "investigation"]

    result = graph_module.run_investigation_graph(
        105, None, invalid_loader
    )

    assert result["status"] == "error"
    assert "did not return a dictionary" in result["error"]
    assert result["completed_steps"] == []


def test_missing_incident_id():
    """Workflow must reject investigations without an incident ID."""

    def loader(incident_db_id, db):
        return {
            "status": "success",
            "severity": "high",
        }

    result = graph_module.run_investigation_graph(
        106, None, loader
    )

    assert result["status"] == "error"
    assert "missing incident_id" in result["error"]
    assert result["completed_steps"] == []


def test_invalid_rag_context(monkeypatch):
    """Malformed RAG context should be safely normalized."""

    def loader(incident_db_id, db):
        investigation = fake_investigation_loader(
            incident_db_id, db
        )
        investigation["rag_context"] = "invalid context"
        return investigation

    monkeypatch.setattr(
        graph_module,
        "generate_llm_rca",
        lambda investigation: valid_rca_response(),
    )

    result = graph_module.run_investigation_graph(
        107, None, loader
    )

    assert result["status"] == "success"
    assert result["rag_context"] == {}


def test_llm_unexpected_exception(monkeypatch):
    """Unexpected LLM exceptions should be handled."""

    def failing_llm(investigation):
        raise RuntimeError("Unexpected LLM exception")

    monkeypatch.setattr(
        graph_module,
        "generate_llm_rca",
        failing_llm,
    )

    result = graph_module.run_investigation_graph(
        108, None, fake_investigation_loader
    )

    assert result["status"] == "error"
    assert "LLM RCA generation failed" in result["error"]
    assert result["completed_steps"] == [
        "incident_loaded",
        "evidence_prepared",
    ]


def test_invalid_rca_field_type(monkeypatch):
    """RCA validator should reject incorrect field types."""

    invalid_report = valid_rca_response()
    invalid_report["analysis"]["executive_summary"] = ["Invalid type"]

    monkeypatch.setattr(
        graph_module,
        "generate_llm_rca",
        lambda investigation: invalid_report,
    )

    result = graph_module.run_investigation_graph(
        109, None, fake_investigation_loader
    )

    assert result["status"] == "error"
    assert "Invalid type for report field: executive_summary" in (
        result["error"]
    )


def test_loader_error_response():
    """Loader error responses should stop the workflow."""

    def loader(incident_db_id, db):
        return {
            "status": "error",
            "message": "Incident not found",
        }

    result = graph_module.run_investigation_graph(
        110, None, loader
    )

    assert result["status"] == "error"
    assert "Incident not found" in result["error"]
    assert result["completed_steps"] == []
import pytest

import backend.investigation_graph as graph_module


def fake_investigation_loader(incident_db_id, db):
    """Return a sample investigation without accessing the database."""
    return {
        "status": "success",
        "incident_id": "TEST-INCIDENT-001",
        "incident_db_id": incident_db_id,
        "severity": "high",
        "anomaly_score": 0.95,
        "unusual_features": [
            {"feature": "CPU", "z_score": 3.5}
        ],
        "all_features": [],
        "investigation_note": "Test investigation",
        "rag_context": {
            "context": "Sample historical incident context"
        },
    }


def valid_rca_response():
    """Return a structurally valid mock RCA report."""
    return {
        "status": "success",
        "analysis": {
            "executive_summary": "A test anomaly was detected.",
            "incident_assessment": "The incident requires investigation.",
            "root_cause_hypotheses": [
                "Possible CPU resource pressure."
            ],
            "recommended_actions": [
                "Review CPU metrics."
            ],
            "additional_data_needed": [
                "Historical CPU utilization."
            ],
            "limitations": [
                "This is a mock test report."
            ],
        },
    }


def test_successful_investigation_workflow(monkeypatch):
    """All four LangGraph steps should complete successfully."""

    monkeypatch.setattr(
        graph_module,
        "generate_llm_rca",
        lambda investigation: valid_rca_response(),
    )

    result = graph_module.run_investigation_graph(
        incident_db_id=101,
        db=None,
        investigation_loader=fake_investigation_loader,
    )

    assert result["status"] == "success"

    assert result["incident_id"] == "TEST-INCIDENT-001"

    assert result["completed_steps"] == [
        "incident_loaded",
        "evidence_prepared",
        "llm_rca_generated",
        "report_validated",
    ]

    assert result["rca"]["status"] == "success"

    assert result["evidence"]["severity"] == "high"

    assert result["rag_context"]["context"] == (
        "Sample historical incident context"
    )

    assert "does not execute remediation actions" in (
        result["safety_note"]
    )


def test_incident_loading_failure(monkeypatch):
    """The workflow should stop if incident loading fails."""

    def failing_loader(incident_db_id, db):
        raise ValueError("Test database error")

    def unexpected_rca_call(investigation):
        pytest.fail("RCA should not run after loading failure.")

    monkeypatch.setattr(
        graph_module,
        "generate_llm_rca",
        unexpected_rca_call,
    )

    result = graph_module.run_investigation_graph(
        incident_db_id=102,
        db=None,
        investigation_loader=failing_loader,
    )

    assert result["status"] == "error"
    assert "Incident loading failed" in result["error"]
    assert result["completed_steps"] == []


def test_llm_rca_failure(monkeypatch):
    """The workflow should stop when RCA generation fails."""

    monkeypatch.setattr(
        graph_module,
        "generate_llm_rca",
        lambda investigation: {
            "status": "error",
            "message": "Mock LLM failure",
        },
    )

    result = graph_module.run_investigation_graph(
        incident_db_id=103,
        db=None,
        investigation_loader=fake_investigation_loader,
    )

    assert result["status"] == "error"
    assert "LLM RCA generation failed" in result["error"]

    assert result["completed_steps"] == [
        "incident_loaded",
        "evidence_prepared",
    ]


def test_invalid_rca_report(monkeypatch):
    """The workflow should reject an RCA report with missing fields."""

    monkeypatch.setattr(
        graph_module,
        "generate_llm_rca",
        lambda investigation: {
            "status": "success",
            "analysis": {
                "executive_summary": "Incomplete report."
            },
        },
    )

    result = graph_module.run_investigation_graph(
        incident_db_id=104,
        db=None,
        investigation_loader=fake_investigation_loader,
    )

    assert result["status"] == "error"
    assert "RCA report validation failed" in result["error"]
    assert "Missing required report field" in result["error"]

    assert result["completed_steps"] == [
        "incident_loaded",
        "evidence_prepared",
        "llm_rca_generated",
    ]
