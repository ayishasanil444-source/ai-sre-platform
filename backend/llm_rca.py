"""
LLM-powered root-cause analysis for the AI SRE platform.

This module turns an existing statistical investigation and its RAG evidence
into structured, evidence-grounded RCA hypotheses and safe recommendations.
It does not execute remediation actions.
"""

import json
import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")


SYSTEM_INSTRUCTIONS = """
You are an experienced Site Reliability Engineering incident analyst.

Analyze only the evidence supplied in the user payload. Do not invent metric
names, infrastructure components, logs, events, or causes.

Important constraints:
- The Server Machine Dataset (SMD) feature columns are anonymous dimensions.
  Refer to them as feature indices and/or original SMD columns. Never call
  them CPU, RAM, latency, disk, or network metrics unless the evidence
  explicitly supplies that mapping.
- Statistical deviations and anomaly scores indicate unusual behavior; they
  do not prove a root cause.
- Retrieved historical incidents and runbooks are supporting context, not
  proof that the current incident has the same cause.
- Separate observed evidence, possible hypotheses, and unknown information.
- Recommend safe diagnostic checks first. Do not recommend destructive
  commands, automatic restarts, configuration changes, or data deletion.
- Do not claim that you executed any action.
- If evidence is insufficient, say so and recommend what data to collect.

Return ONLY valid JSON with this exact top-level structure:
{
  "executive_summary": "string",
  "incident_assessment": "string",
  "root_cause_hypotheses": [
    {
      "hypothesis": "string",
      "confidence": "low | medium | high",
      "supporting_evidence": ["string"],
      "contradicting_or_missing_evidence": ["string"],
      "validation_steps": ["string"]
    }
  ],
  "recommended_actions": [
    {
      "priority": "P1 | P2 | P3",
      "action": "string",
      "reason": "string",
      "risk": "low | medium | high"
    }
  ],
  "additional_data_needed": ["string"],
  "limitations": ["string"]
}
"""


def _build_analysis_payload(investigation: dict[str, Any]) -> dict[str, Any]:
    """Keep the LLM input focused on incident evidence and retrieved context."""
    rag_context = investigation.get("rag_context") or {}

    return {
        "incident": {
            "incident_id": investigation.get("incident_id"),
            "incident_db_id": investigation.get("incident_db_id"),
            "severity": investigation.get("severity"),
            "anomaly_score": investigation.get("anomaly_score"),
            "features_analysed": investigation.get("features_analysed"),
            "training_baseline_source": investigation.get(
                "training_baseline_source"
            ),
        },
        "unusual_features": investigation.get(
            "top_10_unusual_features",
            investigation.get("unusual_features", []),
        ),
        "investigation_note": investigation.get("investigation_note"),
        "rag_context": {
            "status": rag_context.get("status", "unavailable"),
            "similar_incidents": rag_context.get("similar_incidents", []),
            "recommended_runbooks": rag_context.get(
                "recommended_runbooks", []
            ),
            "retrieval_errors": rag_context.get("retrieval_errors", []),
        },
    }


def generate_llm_rca(
    investigation: dict[str, Any],
    model_name: str | None = None,
) -> dict[str, Any]:
    """
    Generate structured RCA hypotheses from a statistical investigation.

    Args:
        investigation: The dictionary returned by the existing investigation
            endpoint.
        model_name: Optional model override. Defaults to OPENAI_MODEL or
            gpt-6-luna.

    Returns:
        A dictionary containing the structured LLM analysis.

    Raises:
        ValueError: If the investigation payload is missing or invalid.
        RuntimeError: If the API request fails or returns invalid JSON.
    """
    if not isinstance(investigation, dict) or not investigation:
        raise ValueError("A non-empty investigation dictionary is required.")

    if not investigation.get("incident_id"):
        raise ValueError("The investigation must contain incident_id.")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Add it to the project .env file."
        )

    payload = _build_analysis_payload(investigation)
    selected_model = model_name or DEFAULT_MODEL

    client = OpenAI(api_key=api_key, timeout=60.0, max_retries=2)

    try:
        response = client.responses.create(
            model=selected_model,
            instructions=SYSTEM_INSTRUCTIONS,
            input=json.dumps(payload, ensure_ascii=False, default=str),
        )
    except Exception as error:
        raise RuntimeError(f"OpenAI RCA request failed: {error}") from error

    response_text = (response.output_text or "").strip()
    if not response_text:
        raise RuntimeError("The OpenAI response was empty.")

    # Be tolerant of JSON wrapped in a Markdown code fence.
    if response_text.startswith("```"):
        response_text = response_text.strip("`")
        if response_text.lower().startswith("json"):
            response_text = response_text[4:].strip()

    try:
        result = json.loads(response_text)
    except json.JSONDecodeError as error:
        raise RuntimeError(
            "The model did not return valid JSON. "
            f"Response preview: {response_text[:500]}"
        ) from error

    required_fields = {
        "executive_summary",
        "incident_assessment",
        "root_cause_hypotheses",
        "recommended_actions",
        "additional_data_needed",
        "limitations",
    }
    missing_fields = required_fields.difference(result)
    if missing_fields:
        raise RuntimeError(
            "The model response is missing required fields: "
            + ", ".join(sorted(missing_fields))
        )

    return {
        "status": "success",
        "incident_id": investigation["incident_id"],
        "model": selected_model,
        "analysis": result,
        "safety_note": (
            "This is an AI-generated assessment based on supplied evidence. "
            "Hypotheses are not confirmed root causes. No remediation action "
            "has been executed."
        ),
    }
