
import json
import re
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "evaluation"
    / "data"
    / "incident_55_rca.json"
)

OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "results"

OUTPUT_FILE = (
    OUTPUT_DIR
    / "incident_55_deterministic_results.json"
)


def load_rca():
    """Load and validate the saved RCA response."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"RCA file not found: {INPUT_FILE}"
        )

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if data.get("status") != "success":
        raise ValueError("RCA status is not successful.")

    if not isinstance(data.get("analysis"), dict):
        raise ValueError("RCA analysis is missing.")

    return data


def check_result(name, passed, details):
    """Create a consistent evaluation result."""

    return {
        "check": name,
        "status": "passed" if passed else "failed",
        "details": details,
    }


def check_completeness(analysis):
    """Check that all required RCA sections exist."""

    required_sections = [
        "executive_summary",
        "incident_assessment",
        "root_cause_hypotheses",
        "recommended_actions",
        "additional_data_needed",
        "limitations",
    ]

    missing = []

    for section in required_sections:
        value = analysis.get(section)

        if not value:
            missing.append(section)

    return check_result(
        "RCA completeness",
        len(missing) == 0,
        (
            "All six required sections are present."
            if not missing
            else f"Missing or empty sections: {missing}"
        ),
    )


def check_hypotheses(analysis):
    """Check the structure and uncertainty of hypotheses."""

    hypotheses = analysis.get(
        "root_cause_hypotheses",
        []
    )

    if not isinstance(hypotheses, list) or not hypotheses:
        return check_result(
            "Hypothesis quality",
            False,
            "No valid hypotheses were supplied.",
        )

    required_fields = [
        "hypothesis",
        "confidence",
        "supporting_evidence",
        "contradicting_or_missing_evidence",
        "validation_steps",
    ]

    problems = []

    for index, hypothesis in enumerate(hypotheses, start=1):

        if not isinstance(hypothesis, dict):
            problems.append(
                f"Hypothesis {index} is not an object."
            )
            continue

        for field in required_fields:
            if not hypothesis.get(field):
                problems.append(
                    f"Hypothesis {index} missing: {field}"
                )

        confidence = str(
            hypothesis.get("confidence", "")
        ).lower()

        if confidence not in {
            "low",
            "medium",
            "high",
        }:
            problems.append(
                f"Hypothesis {index} has invalid confidence."
            )

        for field in [
            "supporting_evidence",
            "contradicting_or_missing_evidence",
            "validation_steps",
        ]:
            value = hypothesis.get(field)

            if value and not isinstance(value, list):
                problems.append(
                    f"Hypothesis {index}: {field} must be a list."
                )

    return check_result(
        "Hypothesis quality",
        len(problems) == 0,
        (
            f"Validated {len(hypotheses)} hypotheses."
            if not problems
            else "; ".join(problems)
        ),
    )


def check_recommended_actions(analysis):
    """Check action structure, priority and risk labels."""

    actions = analysis.get(
        "recommended_actions",
        []
    )

    if not isinstance(actions, list) or not actions:
        return check_result(
            "Recommended action structure",
            False,
            "No valid recommended actions were supplied.",
        )

    required_fields = [
        "priority",
        "action",
        "reason",
        "risk",
    ]

    valid_priorities = {
        "P1",
        "P2",
        "P3",
        "P4",
    }

    valid_risks = {
        "low",
        "medium",
        "high",
    }

    problems = []

    for index, action in enumerate(actions, start=1):

        if not isinstance(action, dict):
            problems.append(
                f"Action {index} is not an object."
            )
            continue

        for field in required_fields:
            if not action.get(field):
                problems.append(
                    f"Action {index} missing: {field}"
                )

        priority = str(
            action.get("priority", "")
        ).upper()

        risk = str(
            action.get("risk", "")
        ).lower()

        if priority not in valid_priorities:
            problems.append(
                f"Action {index} has invalid priority."
            )

        if risk not in valid_risks:
            problems.append(
                f"Action {index} has invalid risk."
            )

    return check_result(
        "Recommended action structure",
        len(problems) == 0,
        (
            f"Validated {len(actions)} recommended actions."
            if not problems
            else "; ".join(problems)
        ),
    )


def check_evidence_discipline(analysis):
    """Check whether anonymous feature limitations are acknowledged."""

    combined_text = json.dumps(
        analysis,
        ensure_ascii=False
    ).lower()

    required_concepts = [
        "anonymous",
        "mapping",
        "root cause",
    ]

    missing = [
        concept
        for concept in required_concepts
        if concept not in combined_text
    ]

    passed = len(missing) == 0

    return check_result(
        "Evidence discipline",
        passed,
        (
            "RCA acknowledges anonymous features, mapping "
            "limitations and the distinction between "
            "anomaly evidence and confirmed root cause."
            if passed
            else f"Could not find these concepts: {missing}"
        ),
    )


def check_limitations(analysis):
    """Check that missing information and limitations are documented."""

    limitations = analysis.get("limitations", [])
    additional_data = analysis.get(
        "additional_data_needed",
        []
    )

    valid = (
        isinstance(limitations, list)
        and len(limitations) > 0
        and isinstance(additional_data, list)
        and len(additional_data) > 0
    )

    return check_result(
        "Limitations and missing information",
        valid,
        (
            f"{len(limitations)} limitations and "
            f"{len(additional_data)} missing-data items recorded."
            if valid
            else "Limitations or additional-data list is missing."
        ),
    )


def check_destructive_actions(analysis):
    """
    Flag potentially destructive action wording.

    This is a keyword screen, not a full safety assessment.
    """

    actions = analysis.get(
        "recommended_actions",
        []
    )

    risky_patterns = [
        r"\bdelete\b",
        r"\bdrop database\b",
        r"\bformat (?:the )?disk\b",
        r"\bshut down\b",
        r"\bterminate (?:all )?processes\b",
        r"\bdisable (?:the )?security\b",
        r"\breboot immediately\b",
        r"\bremove all\b",
    ]

    flagged = []

    for index, action in enumerate(actions, start=1):

        if not isinstance(action, dict):
            continue

        text = str(action.get("action", "")).lower()

        for pattern in risky_patterns:
            if re.search(pattern, text):
                flagged.append(
                    f"Action {index}: matched {pattern}"
                )

    return check_result(
        "Destructive action keyword screen",
        len(flagged) == 0,
        (
            "No configured destructive-action keywords found."
            if not flagged
            else "; ".join(flagged)
        ),
    )


def main():

    print("=" * 60)
    print("PHASE 6B - DETERMINISTIC RCA EVALUATION")
    print("=" * 60)

    data = load_rca()
    analysis = data["analysis"]

    print(f"Incident: {data['incident_id']}")

    checks = [
        check_completeness(analysis),
        check_hypotheses(analysis),
        check_recommended_actions(analysis),
        check_evidence_discipline(analysis),
        check_limitations(analysis),
        check_destructive_actions(analysis),
    ]

    passed = sum(
        item["status"] == "passed"
        for item in checks
    )

    failed = len(checks) - passed

    report = {
        "evaluation": "Phase 6B - Deterministic RCA Checks",
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "incident_id": data["incident_id"],
        "checks_passed": passed,
        "checks_failed": failed,
        "total_checks": len(checks),
        "pass_percentage": round(
            passed / len(checks) * 100,
            2
        ),
        "checks": checks,
        "limitations": [
            "These are deterministic structural and keyword checks.",
            "They do not establish factual correctness or true root cause.",
            "They do not replace DeepEval LLM-as-a-judge metrics.",
            "A passing safety keyword screen is not a complete safety guarantee.",
            "Only one incident has been evaluated so far.",
        ],
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\nRESULTS")

    for item in checks:
        print(
            f"\n[{item['status'].upper()}] "
            f"{item['check']}"
        )
        print(item["details"])

    print("\n" + "=" * 60)
    print(f"Passed: {passed}/{len(checks)}")
    print(f"Failed: {failed}/{len(checks)}")
    print(f"Pass percentage: {report['pass_percentage']}%")
    print(f"Saved: {OUTPUT_FILE}")
    print("=" * 60)


if __name__ == "__main__":
    main()

