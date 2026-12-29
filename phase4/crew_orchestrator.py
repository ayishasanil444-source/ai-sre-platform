import argparse
import asyncio
import json
import re
import threading
from concurrent.futures import TimeoutError as FutureTimeoutError
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from crewai import Agent, Crew, LLM, Process, Task
from fastmcp import Client

from phase4.mcp_server import mcp


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

llm = LLM(
    model="ollama/qwen2.5:3b",
    base_url="http://localhost:11434",
    temperature=0.1,
    context_window_size=8192,
)

MCP_TIMEOUT_SECONDS = 60
METRIC_BEFORE_MINUTES = 15
METRIC_AFTER_MINUTES = 5


# ============================================================
# 2. PERSISTENT MCP EVENT LOOP
# ============================================================

_mcp_loop = None
_mcp_loop_thread = None
_mcp_loop_ready = threading.Event()
_mcp_loop_lock = threading.Lock()


def _mcp_loop_worker() -> None:
    global _mcp_loop
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    _mcp_loop = loop
    _mcp_loop_ready.set()
    loop.run_forever()


def get_mcp_event_loop():
    global _mcp_loop_thread

    with _mcp_loop_lock:
        if _mcp_loop_thread is None or not _mcp_loop_thread.is_alive():
            _mcp_loop_ready.clear()
            _mcp_loop_thread = threading.Thread(
                target=_mcp_loop_worker,
                name="ai-sre-mcp-event-loop",
                daemon=True,
            )
            _mcp_loop_thread.start()

    if not _mcp_loop_ready.wait(timeout=10):
        raise RuntimeError("MCP event loop failed to start.")
    if _mcp_loop is None or _mcp_loop.is_closed():
        raise RuntimeError("MCP event loop is unavailable.")
    return _mcp_loop


async def call_mcp_tool(tool_name: str, arguments: dict) -> dict:
    async with Client(mcp) as client:
        result = await client.call_tool(tool_name, arguments)
        if result.is_error:
            raise RuntimeError(f"MCP tool '{tool_name}' returned an error.")
        if result.structured_content is not None:
            return result.structured_content
        raise RuntimeError(
            f"MCP tool '{tool_name}' returned no structured data."
        )


def validate_mcp_response(tool_name: str, response: Any) -> dict:
    """Reject malformed or explicitly unsuccessful MCP tool responses."""
    if not isinstance(response, dict):
        raise RuntimeError(
            f"MCP tool '{tool_name}' returned malformed data: "
            "expected a dictionary."
        )
    if response.get("success") is False:
        message = response.get("error") or response.get("message")
        detail = f" Details: {message}" if message else ""
        raise RuntimeError(
            f"MCP tool '{tool_name}' reported failure.{detail}"
        )
    return response


def fetch_mcp_evidence(
    tool_name: str,
    arguments: dict,
    timeout_seconds: int = MCP_TIMEOUT_SECONDS,
) -> dict:
    loop = get_mcp_event_loop()
    future = asyncio.run_coroutine_threadsafe(
        call_mcp_tool(tool_name, arguments), loop
    )
    try:
        response = future.result(timeout=timeout_seconds)
    except FutureTimeoutError as error:
        future.cancel()
        raise TimeoutError(
            f"MCP tool '{tool_name}' timed out after {timeout_seconds}s."
        ) from error
    return validate_mcp_response(tool_name, response)


# ============================================================
# 3. EVIDENCE EXTRACTION — PYTHON IS THE SOURCE OF FACTS
# ============================================================

def json_text(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)


def find_dict_with_key(value: Any, key: str) -> dict | None:
    if isinstance(value, dict):
        if key in value:
            return value
        for nested in value.values():
            found = find_dict_with_key(nested, key)
            if found is not None:
                return found
    elif isinstance(value, list):
        for nested in value:
            found = find_dict_with_key(nested, key)
            if found is not None:
                return found
    return None


def extract_incident_record(incident_data: dict) -> dict:
    record = find_dict_with_key(incident_data, "incident_id")
    return record if record is not None else incident_data


def extract_incident_timestamp(incident_data: dict) -> datetime | None:
    record = extract_incident_record(incident_data)
    raw = record.get("created_at")
    if not raw:
        return None
    if isinstance(raw, datetime):
        parsed = raw
    else:
        try:
            parsed = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def extract_features(features_data: dict) -> list[dict]:
    raw_features = features_data.get("features", [])
    if not isinstance(raw_features, list):
        return []
    valid = []
    for item in raw_features:
        if not isinstance(item, dict):
            continue
        index = item.get("feature_index")
        value = item.get("feature_value")
        if isinstance(index, int) and isinstance(value, (int, float)):
            valid.append({
                "feature_index": index,
                "feature_value": float(value),
            })
    return valid


def extract_metrics_summary(metrics_data: dict) -> dict:
    summary = metrics_data.get("observation_summary", {})
    scope = metrics_data.get("metric_scope", {})
    window = metrics_data.get("requested_time_window", {})
    return {
        "evidence_status": metrics_data.get(
            "evidence_status", "not_supplied"
        ),
        "total_observations": summary.get("total_observations"),
        "before_incident": summary.get("before_incident"),
        "after_incident": summary.get("after_incident"),
        "scope": scope.get("scope", "unknown"),
        "machine_specific": scope.get("machine_specific"),
        "machine_id_filter_applied": scope.get(
            "machine_id_filter_applied"
        ),
        "window_start": window.get("start"),
        "window_end": window.get("end"),
        "before_minutes": window.get("before_minutes"),
        "after_minutes": window.get("after_minutes"),
        "metrics_returned": len(metrics_data.get("metrics", []))
        if isinstance(metrics_data.get("metrics", []), list)
        else None,
    }


def build_verified_facts(
    incident_db_id: int,
    incident_data: dict,
    features_data: dict,
    metrics_data: dict,
) -> dict:
    incident = extract_incident_record(incident_data)
    features = extract_features(features_data)
    metrics = extract_metrics_summary(metrics_data)
    timestamp = extract_incident_timestamp(incident_data)

    return {
        "incident_db_id": incident_db_id,
        "incident_id": incident.get("incident_id"),
        "severity": incident.get("severity"),
        "status": incident.get("status"),
        "anomaly_score": incident.get("anomaly_score"),
        "machine_id": incident.get("machine_id"),
        "created_at": (
            timestamp.isoformat() if timestamp is not None else None
        ),
        "resolution_notes": incident.get("resolution_notes"),
        "resolved_at": incident.get("resolved_at"),
        "feature_count_reported": features_data.get("feature_count"),
        "feature_count_validated": len(features),
        "feature_indices": [item["feature_index"] for item in features],
        "feature_values": features,
        "metrics": metrics,
        "root_cause": "undetermined",
    }


# ============================================================
# 4. FOUR SPECIALISED AGENTS
# Agents return IDs/enums only. Python writes the final prose.
# ============================================================

anomaly_analyst = Agent(
    role="Anomaly Detection Evidence Analyst",
    goal=(
        "Select the most useful next anomaly-analysis checks from a fixed "
        "allow-list. Do not interpret raw values or write factual claims."
    ),
    backstory=(
        "You are a conservative anomaly analyst. Feature indices are not "
        "semantic names. You return only permitted action identifiers."
    ),
    llm=llm,
    tools=[],
    verbose=True,
    allow_delegation=False,
    max_iter=1,
)

rca_engineer = Agent(
    role="Root Cause Analysis Engineer",
    goal=(
        "Choose an RCA status from the permitted values and select evidence "
        "categories required to establish causation."
    ),
    backstory=(
        "You do not invent causes. You return only the allowed JSON fields "
        "and values. No prose or causal hypotheses."
    ),
    llm=llm,
    tools=[],
    verbose=True,
    allow_delegation=False,
    max_iter=1,
)

evidence_analyst = Agent(
    role="Production Evidence Collection Analyst",
    goal=(
        "Select missing evidence sources that should be collected, using "
        "only the allowed source identifiers."
    ),
    backstory=(
        "You have not queried logs, traces, alerts or deployment systems. "
        "You produce a collection plan by selecting allowed identifiers."
    ),
    llm=llm,
    tools=[],
    verbose=True,
    allow_delegation=False,
    max_iter=1,
)

remediation_advisor = Agent(
    role="Senior SRE Remediation Advisor",
    goal=(
        "Select safe operational next steps from the allowed action "
        "identifiers. Never recommend closing or changing an incident "
        "without verified evidence."
    ),
    backstory=(
        "You are a cautious SRE advisor. You cannot execute production "
        "changes. You select only approved action identifiers."
    ),
    llm=llm,
    tools=[],
    verbose=True,
    allow_delegation=False,
    max_iter=1,
)


# ============================================================
# 5. STRUCTURED OUTPUT CONTRACTS
# ============================================================

ALLOWED_ANOMALY_CHECKS = {
    "obtain_feature_mapping",
    "obtain_machine_baseline",
    "validate_model_threshold",
    "collect_machine_attributed_metrics",
}

ALLOWED_RCA_EVIDENCE = {
    "machine_metrics",
    "application_logs",
    "system_logs",
    "deployment_history",
    "distributed_traces",
}

ALLOWED_EVIDENCE_SOURCES = {
    "machine_metrics",
    "application_logs",
    "system_logs",
    "deployment_history",
    "distributed_traces",
}

ALLOWED_REMEDIATION_ACTIONS = {
    "collect_missing_evidence",
    "correlate_timestamps_and_host_identity",
    "reassess_after_evidence",
    "require_human_approval_before_change",
    "prepare_rollback_before_approved_change",
    "verify_recovery_before_closure",
}

SCHEMAS = {
    "anomaly": {
        "required": {"checks"},
        "allowed": {"checks"},
        "items": ALLOWED_ANOMALY_CHECKS,
    },
    "rca": {
        "required": {"decision", "evidence_required"},
        "allowed": {"decision", "evidence_required"},
        "items": ALLOWED_RCA_EVIDENCE,
    },
    "evidence": {
        "required": {"sources"},
        "allowed": {"sources"},
        "items": ALLOWED_EVIDENCE_SOURCES,
    },
    "remediation": {
        "required": {"actions"},
        "allowed": {"actions"},
        "items": ALLOWED_REMEDIATION_ACTIONS,
    },
}


def extract_json_object(raw: str) -> dict:
    """Parse a JSON object, accepting a surrounding Markdown code fence."""
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("Agent did not return a JSON object.")
    parsed = json.loads(text[start:end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Agent JSON output must be an object.")
    return parsed


def validate_agent_payload(role: str, raw: str) -> dict:
    """Strictly validate role-specific JSON; discard all free-form prose."""
    if role not in SCHEMAS:
        raise ValueError(f"Unknown agent role: {role}")

    payload = extract_json_object(raw)
    schema = SCHEMAS[role]

    if set(payload.keys()) != schema["required"]:
        raise ValueError(
            f"{role} output keys must be exactly "
            f"{sorted(schema['required'])}."
        )

    list_key = next(
        key for key in schema["required"] if key != "decision"
    )
    values = payload.get(list_key)

    if not isinstance(values, list):
        raise ValueError(f"{list_key} must be a JSON list.")
    if len(values) > 6:
        raise ValueError(f"{list_key} contains too many items.")
    if any(not isinstance(item, str) for item in values):
        raise ValueError(f"{list_key} must contain strings.")
    if len(values) != len(set(values)):
        raise ValueError(f"{list_key} contains duplicate items.")
    if not set(values).issubset(schema["items"]):
        invalid = sorted(set(values) - schema["items"])
        raise ValueError(f"Unsupported identifiers: {invalid}")

    if role == "rca" and payload.get("decision") != "undetermined":
        raise ValueError(
            "RCA decision must be 'undetermined' for this evidence contract."
        )

    return payload


# ============================================================
# 6. TASKS — SAME EVIDENCE, DIFFERENT JSON CONTRACTS
# ============================================================

def create_tasks(facts_json: str) -> list[Task]:
    common = (
        "\n\nVERIFIED FACTS (JSON):\n"
        f"{facts_json}\n\n"
        "Return exactly one JSON object. No Markdown, no explanation, "
        "no additional keys, no free-form factual claims. Select only "
        "identifiers from the allowed list in your task."
    )

    tasks = [
        Task(
            description=(
                "You are the Anomaly Detection Evidence Analyst. Select "
                "between zero and four next checks. Allowed identifiers: "
                f"{sorted(ALLOWED_ANOMALY_CHECKS)}. "
                'Return {"checks":["identifier"]}.'
                + common
            ),
            expected_output='JSON: {"checks":["allowed_identifier"]}',
            agent=anomaly_analyst,
        ),
        Task(
            description=(
                "You are the RCA Engineer. For the supplied evidence the "
                "decision must be exactly 'undetermined'. Select missing "
                "evidence categories. Allowed identifiers: "
                f"{sorted(ALLOWED_RCA_EVIDENCE)}. "
                'Return {"decision":"undetermined",'
                '"evidence_required":["identifier"]}.'
                + common
            ),
            expected_output=(
                'JSON: {"decision":"undetermined",'
                '"evidence_required":["allowed_identifier"]}'
            ),
            agent=rca_engineer,
        ),
        Task(
            description=(
                "You are the Production Evidence Analyst. Select missing "
                "sources that should be collected. Allowed identifiers: "
                f"{sorted(ALLOWED_EVIDENCE_SOURCES)}. "
                'Return {"sources":["identifier"]}.'
                + common
            ),
            expected_output='JSON: {"sources":["allowed_identifier"]}',
            agent=evidence_analyst,
        ),
        Task(
            description=(
                "You are the SRE Remediation Advisor. Select safe next "
                "actions only. Do not select incident closure or a specific "
                "production fix. Allowed identifiers: "
                f"{sorted(ALLOWED_REMEDIATION_ACTIONS)}. "
                'Return {"actions":["identifier"]}.'
                + common
            ),
            expected_output='JSON: {"actions":["allowed_identifier"]}',
            agent=remediation_advisor,
        ),
    ]
    return tasks


# ============================================================
# 7. DETERMINISTIC RENDERING OF VALIDATED AGENT IDENTIFIERS
# ============================================================

ANOMALY_TEXT = {
    "obtain_feature_mapping": (
        "Obtain the documented mapping between feature indices and their "
        "actual metric meanings."
    ),
    "obtain_machine_baseline": (
        "Obtain a machine-specific historical baseline before interpreting "
        "the stored feature values."
    ),
    "validate_model_threshold": (
        "Verify the model version and its documented decision threshold "
        "before interpreting the anomaly score."
    ),
    "collect_machine_attributed_metrics": (
        "Collect metrics that include a verified machine identifier and "
        "timestamps around the incident."
    ),
}

RCA_TEXT = {
    "machine_metrics": "Machine-attributed metrics around the incident.",
    "application_logs": "Application logs correlated to the incident time.",
    "system_logs": "Operating-system and service logs for the affected host.",
    "deployment_history": "Deployment and configuration-change history.",
    "distributed_traces": "Distributed traces and request/error identifiers.",
}

EVIDENCE_TEXT = {
    "machine_metrics": (
        "Collect CPU, memory, disk and network metrics with machine identity "
        "and timestamps."
    ),
    "application_logs": (
        "Retrieve application logs for the affected host and correlate "
        "their timestamps with the incident."
    ),
    "system_logs": (
        "Retrieve operating-system and service logs for the affected host."
    ),
    "deployment_history": (
        "Review deployment and configuration changes around the incident."
    ),
    "distributed_traces": (
        "Collect distributed traces and request/error identifiers if "
        "instrumentation is available."
    ),
}

REMEDIATION_TEXT = {
    "collect_missing_evidence": (
        "Collect missing diagnostic evidence before selecting a fix."
    ),
    "correlate_timestamps_and_host_identity": (
        "Correlate evidence by timestamp and verify host identity before "
        "attributing it to the incident machine."
    ),
    "reassess_after_evidence": (
        "Reassess severity and root cause only after the missing evidence "
        "has been reviewed."
    ),
    "require_human_approval_before_change": (
        "Require an authorised engineer to approve any production change."
    ),
    "prepare_rollback_before_approved_change": (
        "For any future approved change, document rollback steps first."
    ),
    "verify_recovery_before_closure": (
        "Verify recovery using relevant monitoring evidence before closing "
        "the incident."
    ),
}


def render_selected_items(
    identifiers: list[str],
    dictionary: dict[str, str],
    fallback: list[str],
) -> list[str]:
    rendered = [dictionary[item] for item in identifiers]
    return rendered if rendered else fallback


def process_agent_outputs(raw_outputs: list[str]) -> tuple[dict, dict]:
    """Validate each JSON response and replace invalid output safely."""
    defaults = {
        "anomaly": {
            "checks": [
                "obtain_feature_mapping",
                "obtain_machine_baseline",
                "validate_model_threshold",
            ]
        },
        "rca": {
            "decision": "undetermined",
            "evidence_required": [
                "machine_metrics",
                "application_logs",
                "system_logs",
                "deployment_history",
            ],
        },
        "evidence": {
            "sources": [
                "machine_metrics",
                "application_logs",
                "system_logs",
                "deployment_history",
                "distributed_traces",
            ]
        },
        "remediation": {
            "actions": [
                "collect_missing_evidence",
                "correlate_timestamps_and_host_identity",
                "require_human_approval_before_change",
                "prepare_rollback_before_approved_change",
                "verify_recovery_before_closure",
            ]
        },
    }

    roles = ("anomaly", "rca", "evidence", "remediation")
    accepted = {}
    validation = {}

    # Process every expected role, even if CrewAI returns fewer task outputs.
    # Missing responses use deterministic defaults rather than causing a
    # later KeyError while building the report.
    for index, role in enumerate(roles):
        raw = raw_outputs[index] if index < len(raw_outputs) else ""
        try:
            accepted[role] = validate_agent_payload(role, raw)
            validation[role] = "accepted"
        except (ValueError, json.JSONDecodeError, TypeError) as error:
            accepted[role] = defaults[role]
            validation[role] = f"fallback_used: {error}"

    return accepted, validation


def build_agent_sections(
    payloads: dict,
    feature_count: int = 0,
) -> dict[str, str]:
    anomaly_checks = render_selected_items(
        payloads["anomaly"]["checks"],
        ANOMALY_TEXT,
        ["Obtain the feature mapping and a machine-specific baseline."],
    )
    rca_evidence = render_selected_items(
        payloads["rca"]["evidence_required"],
        RCA_TEXT,
        ["Obtain machine-attributed metrics and correlated service logs."],
    )
    evidence_sources = render_selected_items(
        payloads["evidence"]["sources"],
        EVIDENCE_TEXT,
        ["Collect machine-attributed metrics and correlated service logs."],
    )
    remediation_actions = render_selected_items(
        payloads["remediation"]["actions"],
        REMEDIATION_TEXT,
        [
            "Collect missing diagnostic evidence before selecting a fix.",
            "Require human approval before any production change.",
        ],
    )

    if feature_count == 0:
        anomaly_intro = (
            "No valid numerical feature records were available for this "
            "incident. Feature-level analysis cannot be performed."
        )
    else:
        anomaly_intro = (
            "The stored feature values are present, but their semantic "
            "mapping and machine-specific baseline were not supplied. "
            "No feature-level normality conclusion is made."
        )

    return {
        "anomaly": (
            anomaly_intro + "\\n"
            + "\\n".join(f"- {item}" for item in anomaly_checks)
        ),
        "rca": (
            "RCA decision: Root cause undetermined: insufficient evidence.\\n"
            "Evidence required:\\n"
            + "\\n".join(f"- {item}" for item in rca_evidence)
        ),
        "evidence": (
            "Recommended evidence collection:\\n"
            + "\\n".join(f"- {item}" for item in evidence_sources)
        ),
        "remediation": (
            "Safe operational next steps:\\n"
            + "\\n".join(f"- {item}" for item in remediation_actions)
            + "\\n- Do not apply an unverified production fix."
        ),
    }


# ============================================================
# 8. FINAL REPORT — VERIFIED FACTS ARE NEVER LLM-GENERATED
# ============================================================

def build_final_report(
    facts: dict,
    incident_data: dict,
    features_data: dict,
    metrics_data: dict,
    sections: dict,
    validation: dict,
) -> str:
    lines = [
        "=" * 76,
        "AI SRE INCIDENT INVESTIGATION REPORT",
        "=" * 76,
        "",
        "REPORTING POLICY",
        "- Incident facts and raw evidence are generated from MCP responses.",
        "- All four agents received the same pre-fetched evidence summary.",
        "- Agents returned restricted JSON identifiers, not factual prose.",
        "- Python validated identifiers and generated the advisory wording.",
        "- Agent recommendations are not verified findings.",
        "",
        "1. VERIFIED INCIDENT DETAILS",
        f"- Internal database ID: {facts['incident_db_id']}",
        f"- Incident ID: {facts.get('incident_id')}",
        f"- Severity: {facts.get('severity')}",
        f"- Status: {facts.get('status')}",
        f"- Anomaly score: {facts.get('anomaly_score')}",
        f"- Machine ID: {facts.get('machine_id')}",
        f"- Created at: {facts.get('created_at')}",
        f"- Resolution notes: {facts.get('resolution_notes')}",
        f"- Resolved at: {facts.get('resolved_at')}",
        "",
        "2. STORED FEATURE EVIDENCE",
        f"- Feature count reported by MCP: {facts['feature_count_reported']}",
        f"- Valid numerical feature records: {facts['feature_count_validated']}",
        "- Feature indices are identifiers, not semantic metric names.",
        json_text(features_data),
        "",
        "3. TIME-AWARE SYSTEM METRICS",
        f"- Evidence status: {facts['metrics']['evidence_status']}",
        f"- Total observations: {facts['metrics']['total_observations']}",
        f"- Metric scope: {facts['metrics']['scope']}",
        f"- Machine-specific: {facts['metrics']['machine_specific']}",
        f"- Machine filter applied: "
        f"{facts['metrics']['machine_id_filter_applied']}",
        f"- Requested window start: {facts['metrics']['window_start']}",
        f"- Requested window end: {facts['metrics']['window_end']}",
        f"- Before incident (minutes): {facts['metrics']['before_minutes']}",
        f"- After incident (minutes): {facts['metrics']['after_minutes']}",
        f"- Metric records returned: {facts['metrics']['metrics_returned']}",
        json_text(metrics_data),
        "",
        "4. EVIDENCE LIMITATIONS",
        "- Zero returned metric observations do not establish normality.",
        "- System-wide unattributed metrics cannot be assigned to a host.",
        (
            "- No valid numerical feature records were available."
            if facts["feature_count_validated"] == 0
            else (
                "- Feature records are available, but their semantic "
                f"mapping was not supplied (validated count: "
                f"{facts['feature_count_validated']})."
            )
        ),
        "- No logs, traces, alert history or deployment records were retrieved.",
        "- An anomaly score alone does not establish a root cause.",
        "",
        "5. ROOT CAUSE ASSESSMENT",
        "Root cause undetermined: insufficient evidence.",
        "",
        "6. SPECIALIST ADVISORIES — PYTHON-VALIDATED",
    ]

    order = (
        ("Anomaly Detection Analyst", "anomaly"),
        ("RCA Engineer", "rca"),
        ("Production Evidence Analyst", "evidence"),
        ("SRE Remediation Advisor", "remediation"),
    )

    for number, (heading, key) in enumerate(order, start=1):
        lines.extend([
            "",
            f"6.{number} {heading}",
            sections[key],
            f"Structured output validation: {validation[key]}",
        ])

    lines.extend([
        "",
        "7. HUMAN REVIEW AND CHANGE CONTROL",
        "- Collect and correlate missing evidence before selecting a fix.",
        "- Verify host identity and timestamps before attributing metrics.",
        "- Require authorised human approval for production changes.",
        "- Define rollback and post-change verification for approved changes.",
        "- Verify recovery before marking the incident resolved.",
        "",
        "=" * 76,
        "END OF REPORT",
        "=" * 76,
    ])
    return "\n".join(lines)


# ============================================================
# 9. INVESTIGATION ORCHESTRATION
# ============================================================

def extract_raw_task_outputs(result: Any, expected_count: int = 4) -> list[str]:
    """Extract task outputs, filling missing agent responses with empty strings."""
    task_outputs = getattr(result, "tasks_output", []) if result is not None else []
    raw_outputs = []
    for index in range(expected_count):
        if index < len(task_outputs):
            raw_outputs.append(str(task_outputs[index].raw))
        else:
            raw_outputs.append("")
    return raw_outputs


def run_crew_safely(crew: Crew) -> tuple[list[str], str | None]:
    """Run the crew and convert a crew-level failure into safe fallbacks."""
    try:
        result = crew.kickoff()
        return extract_raw_task_outputs(result), None
    except Exception as error:
        return [""] * 4, type(error).__name__


def run_investigation(incident_db_id: int) -> str:
    if incident_db_id <= 0:
        raise ValueError("Incident database ID must be positive.")

    print("\n[1/3] Retrieving incident details...")
    incident_data = fetch_mcp_evidence(
        "get_incident_details",
        {"incident_db_id": incident_db_id},
    )

    print("[2/3] Retrieving stored incident features...")
    features_data = fetch_mcp_evidence(
        "get_incident_features",
        {"incident_db_id": incident_db_id},
    )

    print("[3/3] Retrieving time-aware system metrics...")
    metrics_data = fetch_mcp_evidence(
        "get_system_metrics",
        {
            "incident_db_id": incident_db_id,
            "before_minutes": METRIC_BEFORE_MINUTES,
            "after_minutes": METRIC_AFTER_MINUTES,
        },
    )

    facts = build_verified_facts(
        incident_db_id,
        incident_data,
        features_data,
        metrics_data,
    )

    # Keep the prompt evidence compact. Raw evidence is retained in the
    # deterministic final report, but agents receive the validated summary.
    facts_json = json_text(facts)

    print("\nStarting four specialised CrewAI agents...")
    tasks = create_tasks(facts_json)
    crew = Crew(
        agents=[
            anomaly_analyst,
            rca_engineer,
            evidence_analyst,
            remediation_advisor,
        ],
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
        memory=False,
    )

    raw_outputs, crew_error = run_crew_safely(crew)
    payloads, validation = process_agent_outputs(raw_outputs)
    if crew_error is not None:
        for role in ("anomaly", "rca", "evidence", "remediation"):
            validation[role] = (
                f"fallback_used: Crew execution failed ({crew_error})."
            )
    sections = build_agent_sections(payloads, facts['feature_count_validated'])

    return build_final_report(
        facts=facts,
        incident_data=incident_data,
        features_data=features_data,
        metrics_data=metrics_data,
        sections=sections,
        validation=validation,
    )


# ============================================================
# 10. COMMAND-LINE ENTRY POINT
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Four-agent AI SRE investigation with validated outputs"
    )
    parser.add_argument(
        "--incident-id",
        type=int,
        required=True,
        help="Internal incident database ID.",
    )
    args = parser.parse_args()

    print("\nStarting AI SRE incident investigation...")
    print("LLM: Ollama qwen2.5:3b")
    print("CrewAI agents: 4")
    print("MCP evidence calls: 3 (once each)")
    print("Agent output: restricted JSON identifiers")
    print("Final report: generated and validated by Python")

    report = run_investigation(args.incident_id)
    print("\n" + report)
