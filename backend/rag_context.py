
from typing import Any

from backend.rag import search_knowledge


def retrieve_incident_context(
    query: str,
    incident_limit: int = 3,
    runbook_limit: int = 3
) -> dict[str, Any]:
    """
    Retrieve similar historical incidents and relevant runbooks.

    RAG failures are handled gracefully so that the existing
    statistical investigation can continue.
    """

    result = {
        "status": "available",
        "query": query,
        "similar_incidents": [],
        "recommended_runbooks": [],
        "retrieval_errors": []
    }

    # Retrieve similar historical incidents.
    try:
        result["similar_incidents"] = search_knowledge(
            query=query,
            limit=incident_limit,
            record_type="incident"
        )

    except Exception as error:
        result["retrieval_errors"].append({
            "source": "historical_incidents",
            "message": str(error)
        })

    # Retrieve relevant troubleshooting runbooks.
    try:
        result["recommended_runbooks"] = search_knowledge(
            query=query,
            limit=runbook_limit,
            record_type="runbook"
        )

    except Exception as error:
        result["retrieval_errors"].append({
            "source": "runbooks",
            "message": str(error)
        })

    # Report the retrieval outcome.
    if result["retrieval_errors"]:
        if (
            result["similar_incidents"]
            or result["recommended_runbooks"]
        ):
            result["status"] = "partial"
        else:
            result["status"] = "unavailable"

    return result
