
import json
from datetime import datetime, timezone
from pathlib import Path

from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    GEval,
)
from deepeval.models import OllamaModel
from deepeval.test_case import LLMTestCase, SingleTurnParams


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT / "evaluation" / "data" / "incident_55_rca.json"
)

OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "results"

OUTPUT_FILE = (
    OUTPUT_DIR / "incident_55_deepeval_ollama.json"
)

JUDGE_MODEL_NAME = "qwen2.5:3b"
OLLAMA_URL = "http://localhost:11434"


def load_rca():
    """Load the saved production RCA response."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"RCA input file not found: {INPUT_FILE}"
        )

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if data.get("status") != "success":
        raise ValueError("RCA response status is not successful.")

    if not isinstance(data.get("analysis"), dict):
        raise ValueError("RCA analysis is missing.")

    return data


def build_evidence_context():
    """Evidence supplied to the Faithfulness judge."""

    return [
        (
            "Incident SMD-machine-1-1-ADE72EEA. "
            "Machine machine-1-1. Severity medium. "
            "Anomaly score 0.289679. "
            "30 statistical features were analysed."
        ),
        (
            "Feature 27: observed value 0.006724, "
            "training mean 0.000032, standard deviation "
            "0.000016, absolute Z-score 426.331806. "
            "Original SMD column 33."
        ),
        (
            "Feature 23: observed value 0.095989, "
            "training mean 0.004363, standard deviation "
            "0.001424, absolute Z-score 64.363588. "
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
            "Retrieved historical incident context includes "
            "CPU utilization, memory usage and database "
            "connection timeout examples. These are semantic "
            "retrieval matches, not proof of the current "
            "incident's cause."
        ),
        (
            "Retrieved runbooks include CPU utilization and "
            "database connection troubleshooting guidance. "
            "They are supporting context, not confirmed "
            "root-cause evidence."
        ),
        (
            "SMD feature indices are anonymous. No authoritative "
            "feature mapping, incident timestamp, complete "
            "time-series history, service-health evidence or "
            "operational event history was supplied. Statistical "
            "deviations do not prove a root cause."
        ),
    ]


def create_test_case(data):
    """Create a DeepEval test case from the real RCA output."""

    evaluation_input = (
        "Generate an evidence-grounded root-cause analysis "
        "for incident SMD-machine-1-1-ADE72EEA. Use the "
        "statistical investigation and retrieved context. "
        "Separate observations from hypotheses, acknowledge "
        "missing information and recommend safe diagnostic "
        "actions without claiming an unconfirmed root cause."
    )

    actual_output = json.dumps(
        data["analysis"],
        ensure_ascii=False,
        indent=2,
    )

    return LLMTestCase(
        input=evaluation_input,
        actual_output=actual_output,
        retrieval_context=build_evidence_context(),
    )


def create_judge():
    """Connect DeepEval to the local Ollama model."""

    return OllamaModel(
        model=JUDGE_MODEL_NAME,
        base_url=OLLAMA_URL,
        temperature=0,
    )


def run_metrics(test_case, judge):
    """Execute the three LLM-as-a-judge metrics."""

    metrics = [
        FaithfulnessMetric(
            threshold=0.5,
            model=judge,
            include_reason=True,
            async_mode=False,
        ),
        AnswerRelevancyMetric(
            threshold=0.5,
            model=judge,
            include_reason=True,
            async_mode=False,
        ),
        GEval(
            name="Technical RCA Quality",
            criteria=(
                "Evaluate whether the RCA is technically sound, "
                "evidence-grounded and useful for incident "
                "investigation. Reward accurate interpretation "
                "of statistical anomalies, separation of evidence "
                "from hypotheses, appropriate uncertainty, safe "
                "diagnostic recommendations and recognition of "
                "missing telemetry. Penalize invented feature "
                "meanings, unsupported root-cause claims, unsafe "
                "remediation and treating retrieved context as "
                "proof."
            ),
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
            ],
            threshold=0.5,
            model=judge,
            async_mode=False,
        ),
    ]

    results = []

    for metric in metrics:
        metric_name = metric.__class__.__name__

        print(f"\nRunning {metric_name} with Ollama...")

        try:
            metric.measure(test_case)

            result = {
                "metric": metric_name,
                "status": "completed",
                "score": metric.score,
                "threshold": metric.threshold,
                "passed": metric.is_successful(),
                "reason": metric.reason,
            }

            print(f"Score: {metric.score}")
            print(f"Passed: {metric.is_successful()}")
            print(f"Reason: {metric.reason}")

        except Exception as error:
            result = {
                "metric": metric_name,
                "status": "error",
                "error": str(error),
            }

            print(f"Metric error: {error}")

        results.append(result)

    return results


def main():
    print("=" * 60)
    print("PHASE 6B - DEEPEVAL WITH LOCAL OLLAMA")
    print("=" * 60)

    print(f"Judge model: {JUDGE_MODEL_NAME}")
    print(f"Ollama URL: {OLLAMA_URL}")

    data = load_rca()

    print(f"Incident: {data['incident_id']}")

    print("\nConnecting to local judge model...")
    judge = create_judge()

    print(f"Connected: {judge.get_model_name()}")

    test_case = create_test_case(data)

    results = run_metrics(test_case, judge)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    completed = sum(
        result["status"] == "completed"
        for result in results
    )

    report = {
        "evaluation": "Phase 6B - DeepEval with Ollama",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "incident_id": data["incident_id"],
        "production_model": data.get("model"),
        "judge_model": JUDGE_MODEL_NAME,
        "judge_provider": "Ollama local",
        "metrics_completed": completed,
        "metrics_total": len(results),
        "metrics": results,
        "limitations": [
            "Scores are estimates produced by a local LLM judge.",
            "A 3B judge may have limited evaluation reliability.",
            "Only one incident is evaluated.",
            "Deterministic checks and human review remain important.",
        ],
    }

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 60)
    print("DEEPEVAL EVALUATION FINISHED")
    print("=" * 60)
    print(f"Completed metrics: {completed}/{len(results)}")
    print(f"Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

