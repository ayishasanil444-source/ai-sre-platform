
"""
LangGraph-based multi-step incident investigation workflow.

Reuses the existing statistical investigation, RAG and LLM RCA modules.
Adds optional, privacy-conscious Langfuse tracing.
Does not execute remediation actions.
"""

import logging
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from backend.llm_rca import generate_llm_rca


logger = logging.getLogger(__name__)

_LANGFUSE_CLIENT = None
_LANGFUSE_INITIALIZED = False


class InvestigationState(TypedDict, total=False):
    incident_db_id: int
    db: Any
    investigation_loader: Callable[..., dict[str, Any]]

    investigation: dict[str, Any]
    evidence: dict[str, Any]
    rag_context: dict[str, Any]
    rca_result: dict[str, Any]

    completed_steps: list[str]
    status: str
    error: str


def _get_langfuse_client():
    """
    Initialize Langfuse lazily.

    Langfuse is optional. Missing credentials or SDK errors
    must never prevent an investigation from running.

    Initialization failures are not permanently cached, allowing
    a later attempt to recover from temporary configuration issues.
    """

    global _LANGFUSE_CLIENT, _LANGFUSE_INITIALIZED

    if _LANGFUSE_INITIALIZED:
        return _LANGFUSE_CLIENT

    try:
        from dotenv import load_dotenv

        load_dotenv()

        import os

        public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
        secret_key = os.getenv("LANGFUSE_SECRET_KEY")

        if not public_key or not secret_key:
            logger.info(
                "Langfuse tracing disabled: credentials not configured."
            )
            _LANGFUSE_INITIALIZED = True
            return None

        from langfuse import get_client

        client = get_client()

        _LANGFUSE_CLIENT = client
        _LANGFUSE_INITIALIZED = True

        return _LANGFUSE_CLIENT

    except Exception as error:
        logger.warning(
            "Langfuse initialization failed. "
            "Continuing without tracing: %s",
            type(error).__name__,
        )

        _LANGFUSE_CLIENT = None
        _LANGFUSE_INITIALIZED = False

        return None


def _safe_observation_update(
    observation: Any,
    node_name: str,
    *,
    output: dict[str, Any],
    level: str = "DEFAULT",
    status_message: str | None = None,
) -> None:
    """
    Update Langfuse without allowing tracing failures
    to interrupt the investigation workflow.
    """

    try:
        observation.update(
            output=output,
            level=level,
            status_message=status_message,
        )

    except Exception as error:
        logger.warning(
            "Langfuse observation update failed for %s: %s",
            node_name,
            type(error).__name__,
        )


def _safe_context_exit(
    observation_context: Any,
    observation_name: str,
) -> None:
    """Finalize a Langfuse context without affecting the workflow."""

    if observation_context is None:
        return

    try:
        observation_context.__exit__(None, None, None)

    except Exception as error:
        logger.warning(
            "Langfuse observation finalization failed for %s: %s",
            observation_name,
            type(error).__name__,
        )


def _run_traced_node(
    node_name: str,
    node_function: Callable[[InvestigationState], dict[str, Any]],
    state: InvestigationState,
) -> dict[str, Any]:
    """
    Execute one graph node with an optional Langfuse span.

    Only safe workflow metadata is recorded.
    Raw incident evidence and RCA content are excluded.

    Tracing is fail-open: a Langfuse failure must not
    prevent the investigation node from executing.
    """

    client = _get_langfuse_client()

    if client is None:
        return node_function(state)

    observation_context = None
    observation = None

    try:
        observation_context = client.start_as_current_observation(
            as_type="span",
            name=node_name,
            input={
                "workflow": "langgraph_incident_investigation",
            },
        )

        observation = observation_context.__enter__()

    except Exception as error:
        logger.warning(
            "Langfuse span unavailable for %s: %s",
            node_name,
            type(error).__name__,
        )

        return node_function(state)

    try:
        result = node_function(state)

        node_failed = result.get("status") == "error"

        output = {
            "status": result.get(
                "status",
                state.get("status"),
            ),
            "completed_steps": result.get(
                "completed_steps",
                state.get("completed_steps", []),
            ),
            "error_type": "NodeError" if node_failed else None,
        }

        _safe_observation_update(
            observation,
            node_name,
            output=output,
            level="ERROR" if node_failed else "DEFAULT",
            status_message=(
                "Investigation node failed."
                if node_failed
                else None
            ),
        )

        return result

    except Exception as error:
        _safe_observation_update(
            observation,
            node_name,
            output={
                "status": "error",
                "error_type": type(error).__name__,
            },
            level="ERROR",
            status_message="Investigation node raised an exception.",
        )

        raise

    finally:
        _safe_context_exit(
            observation_context,
            node_name,
        )


def _add_completed_step(
    state: InvestigationState,
    step: str,
) -> list[str]:
    steps = list(state.get("completed_steps", []))
    steps.append(step)
    return steps


def load_incident(state: InvestigationState) -> dict[str, Any]:
    """Load the existing statistical incident investigation."""

    try:
        loader = state["investigation_loader"]

        investigation = loader(
            state["incident_db_id"],
            state["db"],
        )

        if not isinstance(investigation, dict):
            raise ValueError(
                "Investigation loader did not return a dictionary."
            )

        if investigation.get("status") == "error":
            raise ValueError(
                investigation.get(
                    "message",
                    "Incident investigation failed.",
                )
            )

        if not investigation.get("incident_id"):
            raise ValueError("Investigation is missing incident_id.")

        return {
            "investigation": investigation,
            "status": "running",
            "completed_steps": _add_completed_step(
                state,
                "incident_loaded",
            ),
        }

    except Exception as error:
        return {
            "status": "error",
            "error": f"Incident loading failed: {error}",
        }


def prepare_evidence(state: InvestigationState) -> dict[str, Any]:
    """Prepare statistical evidence and reuse existing RAG context."""

    try:
        investigation = state["investigation"]

        unusual_features = investigation.get(
            "top_10_unusual_features",
            investigation.get("unusual_features", []),
        )

        evidence = {
            "incident_id": investigation.get("incident_id"),
            "incident_db_id": investigation.get("incident_db_id"),
            "severity": investigation.get("severity"),
            "anomaly_score": investigation.get("anomaly_score"),
            "unusual_features": unusual_features,
            "all_features": investigation.get("all_features", []),
            "investigation_note": investigation.get("investigation_note"),
        }

        rag_context = investigation.get("rag_context", {})

        if not isinstance(rag_context, dict):
            rag_context = {}

        return {
            "evidence": evidence,
            "rag_context": rag_context,
            "completed_steps": _add_completed_step(
                state,
                "evidence_prepared",
            ),
        }

    except Exception as error:
        return {
            "status": "error",
            "error": f"Evidence preparation failed: {error}",
        }


def generate_rca(state: InvestigationState) -> dict[str, Any]:
    """Generate the LLM root-cause analysis using existing code."""

    try:
        investigation = state["investigation"]

        rca_result = generate_llm_rca(investigation)

        if not isinstance(rca_result, dict):
            raise ValueError("LLM RCA returned an invalid response.")

        if rca_result.get("status") != "success":
            raise ValueError(
                rca_result.get(
                    "message",
                    "LLM RCA generation failed.",
                )
            )

        return {
            "rca_result": rca_result,
            "completed_steps": _add_completed_step(
                state,
                "llm_rca_generated",
            ),
        }

    except Exception as error:
        return {
            "status": "error",
            "error": f"LLM RCA generation failed: {error}",
        }


def validate_report(state: InvestigationState) -> dict[str, Any]:
    """Validate the structure of the generated RCA report."""

    try:
        rca_result = state["rca_result"]
        analysis = rca_result.get("analysis")

        if not isinstance(analysis, dict):
            raise ValueError("RCA analysis must be a dictionary.")

        required_fields = {
            "executive_summary": str,
            "incident_assessment": str,
            "root_cause_hypotheses": list,
            "recommended_actions": list,
            "additional_data_needed": list,
            "limitations": list,
        }

        for field, expected_type in required_fields.items():
            if field not in analysis:
                raise ValueError(
                    f"Missing required report field: {field}"
                )

            if not isinstance(analysis[field], expected_type):
                raise ValueError(
                    f"Invalid type for report field: {field}"
                )

        return {
            "status": "success",
            "completed_steps": _add_completed_step(
                state,
                "report_validated",
            ),
        }

    except Exception as error:
        return {
            "status": "error",
            "error": f"RCA report validation failed: {error}",
        }


def route_after_node(state: InvestigationState) -> str:
    """Stop the workflow if a node reports an error."""

    if state.get("status") == "error":
        return "stop"

    return "continue"


def build_investigation_graph():
    """Build and compile the LangGraph investigation workflow."""

    graph = StateGraph(InvestigationState)

    graph.add_node(
        "load_incident",
        lambda state: _run_traced_node(
            "load-incident",
            load_incident,
            state,
        ),
    )

    graph.add_node(
        "prepare_evidence",
        lambda state: _run_traced_node(
            "prepare-evidence",
            prepare_evidence,
            state,
        ),
    )

    graph.add_node(
        "generate_rca",
        lambda state: _run_traced_node(
            "generate-rca",
            generate_rca,
            state,
        ),
    )

    graph.add_node(
        "validate_report",
        lambda state: _run_traced_node(
            "validate-report",
            validate_report,
            state,
        ),
    )

    graph.add_edge(START, "load_incident")

    graph.add_conditional_edges(
        "load_incident",
        route_after_node,
        {
            "continue": "prepare_evidence",
            "stop": END,
        },
    )

    graph.add_conditional_edges(
        "prepare_evidence",
        route_after_node,
        {
            "continue": "generate_rca",
            "stop": END,
        },
    )

    graph.add_conditional_edges(
        "generate_rca",
        route_after_node,
        {
            "continue": "validate_report",
            "stop": END,
        },
    )

    graph.add_edge("validate_report", END)

    return graph.compile()


def run_investigation_graph(
    incident_db_id: int,
    db: Any,
    investigation_loader: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    """Execute the complete incident investigation workflow."""

    initial_state: InvestigationState = {
        "incident_db_id": incident_db_id,
        "db": db,
        "investigation_loader": investigation_loader,
        "completed_steps": [],
        "status": "running",
    }

    workflow = build_investigation_graph()
    client = _get_langfuse_client()

    if client is None:
        result = workflow.invoke(initial_state)

    else:
        observation_context = None
        root_observation = None

        try:
            observation_context = client.start_as_current_observation(
                as_type="agent",
                name="ai-sre-incident-investigation",
                input={
                    "workflow": "langgraph_incident_investigation",
                },
                metadata={
                    "component": "backend",
                    "workflow_version": "1.0",
                },
            )

            root_observation = observation_context.__enter__()

        except Exception as error:
            logger.warning(
                "Langfuse root trace unavailable. "
                "Continuing without tracing: %s",
                type(error).__name__,
            )

        if root_observation is None:
            result = workflow.invoke(initial_state)

        else:
            try:
                result = workflow.invoke(initial_state)

                root_failed = result.get("status") == "error"

                _safe_observation_update(
                    root_observation,
                    "ai-sre-incident-investigation",
                    output={
                        "status": result.get("status"),
                        "completed_steps": result.get(
                            "completed_steps",
                            [],
                        ),
                        "error_type": (
                            "InvestigationError"
                            if root_failed
                            else None
                        ),
                    },
                    level="ERROR" if root_failed else "DEFAULT",
                    status_message=(
                        "Incident investigation workflow failed."
                        if root_failed
                        else None
                    ),
                )

            except Exception as error:
                _safe_observation_update(
                    root_observation,
                    "ai-sre-incident-investigation",
                    output={
                        "status": "error",
                        "error_type": type(error).__name__,
                    },
                    level="ERROR",
                    status_message=(
                        "Incident investigation raised an exception."
                    ),
                )

                raise

            finally:
                _safe_context_exit(
                    observation_context,
                    "ai-sre-incident-investigation",
                )

                try:
                    client.flush()
                except Exception as error:
                    logger.warning(
                        "Langfuse flush failed: %s",
                        type(error).__name__,
                    )

    if result.get("status") != "success":
        return {
            "status": "error",
            "workflow": "langgraph_incident_investigation",
            "incident_db_id": incident_db_id,
            "completed_steps": result.get("completed_steps", []),
            "error": result.get(
                "error",
                "Investigation workflow failed.",
            ),
        }

    investigation = result["investigation"]

    return {
        "status": "success",
        "workflow": "langgraph_incident_investigation",
        "incident_id": investigation.get("incident_id"),
        "incident_db_id": incident_db_id,
        "completed_steps": result.get("completed_steps", []),
        "evidence": result.get("evidence", {}),
        "rag_context": result.get("rag_context", {}),
        "rca": result.get("rca_result", {}),
        "safety_note": (
            "This workflow provides investigation and diagnostic "
            "recommendations only. It does not execute remediation actions."
        ),
    }
