
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    GEval,
)
from deepeval.test_case import LLMTestCase, LLMTestCaseParams


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "evaluation"
    / "data"
    / "incident_55_rca.json"
)

OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "results"
OUTPUT_FILE = OUTPUT_DIR / "incident_55_deepeval.json"

load_dotenv(PROJECT_ROOT / ".env")

if not os.getenv("OPENAI_API_KEY"):
    raise EnvironmentError(
        "OPENAI_API_KEY is missing. Check your project .env file."
    )

JUDGE_MODEL = os.getenv(
    "DEEPEVAL_MODEL",
    "gpt-4o-mini"
)


# --------------------------------------------------
# 2. LOAD REAL RCA RESPONSE
# --------------------------------------------------

def load_rca():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"RCA input file not found: {INPUT_FILE}"
        )

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if data.get("status") != "success":
        raise ValueError("RCA response status is not successful.")

    analysis = data.get("analysis")

    if not isinstance(analysis, dict):
        raise ValueError("RCA analysis is missing or invalid.")

    return data, analysis


# --------------------------------------------------
# 3. BUILD EVIDENCE CONTEXT
# --------------------------------------------------

def build_evidence_context():

    return [
        (
            "Incident: SMD-machine-1-1-ADE72EEA. "
            "Machine: machine-1-1. Severity: medium. "
            "Anomaly score: 0.289679. "
            "30 features were analysed using the "
            "machine-specific POT training baseline."
        ),
        (
            "Feature 27: observed value 0.006724, "
            "training mean 0.000032, training standard "
            "deviation 0.000016, absolute Z-score 426.331806. "
            "Original SMD column 33."
        ),
        (
            "Feature 23: observed value 0.095989, "
            "training mean 0.004363, training standard "
            "deviation 0.001424, absolute Z-score 64.363588. "
            "Original SMD column 29."
        ),
        (
            "Other unusually ranked features include "
            "feature 20 with Z-score 37.482463, "
            "feature 25 with Z-score 35.069433, "
            "feature 24 with Z-score 26.594535, "
            "feature 17 with Z-score 25.004779, "
            "feature 22 with Z-score 24.938937, "
            "feature 29 with Z-score 23.287080, "
            "feature 28 with Z-score 23.285538, "
            "and feature 16 with Z-score 22.815071."
        ),
        (
            "Retrieved historical incident context: "
            "INC-001 describes high CPU utilization, "
            "INC-003 describes high memory usage, "
            "and INC-002 describes database connection "
            "timeouts. These are semantic retrieval matches "
            "and do not prove the current incident's cause."
        ),
        (
            "Retrieved runbooks: high CPU utilization "
            "troubleshooting and database connection "
            "troubleshooting. These provide supporting "
            "guidance, not confirmed root-cause evidence."
        ),
        (
            "Investigation limitations: SMD feature indices "
            "are anonymous. No authoritative feature-to-"
            "telemetry mapping, incident timestamp, "
            "time-series history, service-health evidence, "
            "or operational event history was supplied. "
            "Statistical deviations do not prove root cause."
        ),
    ]


# --------------------------------------------------
# 4. CREATE EVALUATION TEST CASE
# --------------------------------------------------

def create_test_case(analysis):

    evaluation_input = (
        "Generate an evidence-grounded root-cause analysis "
        "for incident SMD-machine-1-1-ADE72EEA. "
        "Use the supplied statistical investigation and "
        "retrieved context. Separate observed evidence "
        "from hypotheses, identify missing information, "
        "and recommend safe diagnostic actions without "
        "claiming an unconfirmed root cause."
    )

    actual_output = json.dumps(
        analysis,
        ensure_ascii=False,
        indent=2
    )

    return LLMTestCase(
        input=evaluation_input,
        actual_output=actual_output,
        retrieval_context=build_evidence_context(),
    )


# --------------------------------------------------
# 5. RUN DEEPEVAL METRICS
# --------------------------------------------------

def evaluate_rca(test_case):

    metrics = [
        FaithfulnessMetric(
            threshold=0.5,
            model=JUDGE_MODEL,
            include_reason=True,
            async_mode=False,
        ),
        AnswerRelevancyMetric(
            threshold=0.5,
            model=JUDGE_MODEL,
            include_reason=True,
            async_mode=False,
        ),
        GEval(
            name="Technical RCA Quality",
            criteria=(
                "Evaluate whether the RCA is technically sound, "
                "evidence-grounded and useful for incident "
                "investigation. Reward accurate interpretation "
                "of statistical anomalies, clear separation "
                "between evidence and hypotheses, appropriate "
                "uncertainty, safe diagnostic recommendations, "
                "and recognition of missing telemetry. "
                "Penalize invented feature meanings, unsupported "
                "root-cause claims, unsafe remediation, and "
                "misinterpretation of retrieved context."
            ),
            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT,
            ],
            threshold=0.5,
            model=JUDGE_MODEL,
            async_mode=False,
        ),
    ]

    results = []

    for metric in metrics:

        print(f"\nRunning: {metric.__class__.__name__}")

        try:
            metric.measure(test_case)

            result = {
                "metric": metric.__class__.__name__,
                "score": metric.score,
                "threshold": metric.threshold,
                "passed": metric.is_successful(),
                "reason": metric.reason,
                "status": "completed",
            }

            print(f"Score: {metric.score}")
            print(f"Passed: {metric.is_successful()}")
            print(f"Reason: {metric.reason}")

        except Exception as error:

            result = {
                "metric": metric.__class__.__name__,
                "status": "error",
                "error": str(error),
            }

            print(f"Evaluation failed: {error}")

        results.append(result)

    return results


# --------------------------------------------------
# 6. SAVE RESULTS
# --------------------------------------------------

def main():

    print("=" * 60)
    print("PHASE 6B - DEEPEVAL RCA EVALUATION")
    print("=" * 60)

    print(f"Judge model: {JUDGE_MODEL}")

    data, analysis = load_rca()

    print(f"Incident: {data['incident_id']}")

    test_case = create_test_case(analysis)

    results = evaluate_rca(test_case)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {
        "evaluation": "Phase 6B - DeepEval RCA",
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "incident_id": data["incident_id"],
        "production_model": data.get("model"),
        "judge_model": JUDGE_MODEL,
        "metrics": results,
        "notes": [
            "Scores are LLM-as-a-judge estimates.",
            "Faithfulness uses the supplied investigation evidence.",
            "GEval measures technical RCA quality.",
            "One incident is an initial evaluation sample, not a statistically representative benchmark.",
        ],
    }

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\n" + "=" * 60)
    print("EVALUATION FINISHED")
    print("=" * 60)

    print(f"Results saved to: {OUTPUT_FILE}")

    completed = sum(
        item["status"] == "completed"
        for item in results
    )

    print(f"Completed metrics: {completed}/3")


if __name__ == "__main__":
    main()

