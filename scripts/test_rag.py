
from backend.rag import (
    add_knowledge,
    search_knowledge,
    get_knowledge_count
)


def main():

    print("\n=== AI SRE: RAG METADATA FILTER TEST ===\n")

    # ------------------------------------------
    # Historical incidents
    # ------------------------------------------

    incidents = [
        {
            "text": (
                "Production server experienced high CPU utilization. "
                "CPU usage reached 95 percent due to excessive processes. "
                "The incident was resolved by identifying and restarting "
                "the resource-intensive process."
            ),
            "metadata": {
                "incident_id": "INC-001",
                "record_type": "incident",
                "severity": "HIGH",
                "category": "CPU"
            }
        },
        {
            "text": (
                "The application experienced database connection timeouts. "
                "The database connection pool was exhausted, causing "
                "requests to fail. Increasing the connection pool and "
                "restarting the affected service resolved the issue."
            ),
            "metadata": {
                "incident_id": "INC-002",
                "record_type": "incident",
                "severity": "CRITICAL",
                "category": "DATABASE"
            }
        },
        {
            "text": (
                "The production application experienced high memory usage. "
                "Memory consumption reached 92 percent due to a memory leak. "
                "Restarting the affected application temporarily restored "
                "normal memory utilization."
            ),
            "metadata": {
                "incident_id": "INC-003",
                "record_type": "incident",
                "severity": "HIGH",
                "category": "MEMORY"
            }
        }
    ]

    # ------------------------------------------
    # Runbooks
    # ------------------------------------------

    runbooks = [
        {
            "text": (
                "High CPU utilization troubleshooting runbook. "
                "When CPU usage exceeds 90 percent, inspect CPU metrics "
                "and identify resource-intensive processes. Check "
                "application logs and unusual incoming traffic. "
                "Investigate the affected process before taking action. "
                "Follow the approved service restart procedure only "
                "when necessary. Monitor CPU utilization after remediation."
            ),
            "metadata": {
                "runbook_id": "RB-001",
                "record_type": "runbook",
                "category": "CPU",
                "title": "High CPU Utilization Troubleshooting"
            }
        },
        {
            "text": (
                "Database connection timeout troubleshooting runbook. "
                "Check database availability, active connections, "
                "connection pool utilization and application logs. "
                "Investigate connection pool exhaustion and database "
                "performance. Follow approved procedures before changing "
                "connection pool settings or restarting services."
            ),
            "metadata": {
                "runbook_id": "RB-002",
                "record_type": "runbook",
                "category": "DATABASE",
                "title": "Database Connection Troubleshooting"
            }
        }
    ]

    # ------------------------------------------
    # Store knowledge
    # ------------------------------------------

    print("1. Storing knowledge...\n")

    for item in incidents + runbooks:

        point_id = add_knowledge(
            text=item["text"],
            metadata=item["metadata"]
        )

        identifier = (
            item["metadata"].get("incident_id")
            or item["metadata"].get("runbook_id")
        )

        print(f"Stored: {identifier} | {point_id}")

    # ------------------------------------------
    # Verify record counts
    # ------------------------------------------

    print("\n2. Checking record counts...\n")

    print("Total records:", get_knowledge_count())
    print("Incident records:", get_knowledge_count("incident"))
    print("Runbook records:", get_knowledge_count("runbook"))

    # ------------------------------------------
    # Incident-only search
    # ------------------------------------------

    query = (
        "The production server has extremely high "
        "processor utilization."
    )

    print("\n3. Incident-only search...\n")

    incident_results = search_knowledge(
        query,
        limit=5,
        record_type="incident"
    )

    for result in incident_results:

        metadata = result["metadata"]

        print(
            f"{metadata.get('incident_id')} | "
            f"{metadata.get('category')} | "
            f"Score: {result['similarity_score']:.4f}"
        )

    # ------------------------------------------
    # Runbook-only search
    # ------------------------------------------

    print("\n4. Runbook-only search...\n")

    runbook_results = search_knowledge(
        query,
        limit=5,
        record_type="runbook"
    )

    for result in runbook_results:

        metadata = result["metadata"]

        print(
            f"{metadata.get('runbook_id')} | "
            f"{metadata.get('title')} | "
            f"Score: {result['similarity_score']:.4f}"
        )

    # ------------------------------------------
    # Search all knowledge
    # ------------------------------------------

    print("\n5. Search all knowledge...\n")

    all_results = search_knowledge(
        query,
        limit=5
    )

    for result in all_results:

        metadata = result["metadata"]

        identifier = (
            metadata.get("incident_id")
            or metadata.get("runbook_id")
        )

        print(
            f"{identifier} | "
            f"{metadata.get('record_type')} | "
            f"Score: {result['similarity_score']:.4f}"
        )

    # ------------------------------------------
    # Final verification
    # ------------------------------------------

    print("\n=== FINAL VERIFICATION ===")

    print(
        "Incident count correct:",
        get_knowledge_count("incident") == 3
    )

    print(
        "Runbook count correct:",
        get_knowledge_count("runbook") == 2
    )

    print(
        "Incident filter correct:",
        all(
            result["metadata"].get("record_type") == "incident"
            for result in incident_results
        )
    )

    print(
        "Runbook filter correct:",
        all(
            result["metadata"].get("record_type") == "runbook"
            for result in runbook_results
        )
    )


if __name__ == "__main__":
    main()
