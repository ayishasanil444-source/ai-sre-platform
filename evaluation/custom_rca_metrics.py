
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from deepeval.metrics import BaseMetric

from evaluate_rca import load_rca, create_test_case


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "results"
OUTPUT_FILE = (
    OUTPUT_DIR / "incident_55_custom_evidence_quality.json"
)


class RCAEvidenceQualityMetric(BaseMetric):
    """
    Deterministic DeepEval custom metric.

    Evaluates RCA completeness, evidence traceability,
    and uncertainty handling without an external LLM.
    """

    def __init__(self, threshold=0.70):
        self.threshold = threshold
        self.score = 0.0
        self.success = False
        self.reason = ""
        self.error = None
        self.details = []

        self.evaluation_model = "Deterministic Python Rules"
        self.include_reason = True
        self.async_mode = False
        self.strict_mode = False
        self.verbose_mode = False

    @property
    def __name__(self):
        return "RCA Evidence Quality"

    @staticmethod
    def normalize_word(word):
        """Apply lightweight English word normalization."""

        word = word.lower()

        if len(word) > 5 and word.endswith("ies"):
            return word[:-3] + "y"

        if len(word) > 5 and word.endswith("ing"):
            return word[:-3]

        if len(word) > 4 and word.endswith("ed"):
            return word[:-2]

        if len(word) > 4 and word.endswith("s"):
            return word[:-1]

        return word

    @classmethod
    def tokenize(cls, text):
        """Extract normalized meaningful words and numbers."""

        stopwords = {
            "the", "and", "for", "from", "with", "that",
            "this", "have", "has", "are", "was", "were",
            "into", "their", "there", "they", "them",
            "not", "but", "can", "could", "would", "should",
            "its", "our", "your", "which", "while", "where",
            "when", "than", "then", "also", "only", "all",
            "any", "such", "based", "provided", "reported",
            "against", "each", "over", "under", "respectively"
        }

        words = re.findall(
            r"[a-zA-Z]+|\d+(?:\.\d+)?",
            str(text).lower()
        )

        return {
            cls.normalize_word(word)
            for word in words
            if (
                len(word) >= 3
                and word not in stopwords
            )
        }

    @staticmethod
    def extract_numbers(text):
        """Extract numerical anchors from evidence statements."""

        return set(
            re.findall(
                r"\d+(?:\.\d+)?",
                str(text)
            )
        )

    def evidence_is_traceable(
        self,
        evidence,
        retrieval_context
    ):
        """
        Compare evidence against the combined retrieval context.

        A statement is considered traceable when sufficient
        normalized word overlap or numerical overlap exists.

        This is lexical traceability, not semantic verification.
        """

        combined_context = " ".join(
            str(item) for item in retrieval_context
        )

        evidence_tokens = self.tokenize(evidence)
        context_tokens = self.tokenize(combined_context)

        if not evidence_tokens:
            return False, {
                "word_overlap": 0.0,
                "matched_words": [],
                "matched_numbers": []
            }

        matched_words = sorted(
            evidence_tokens.intersection(context_tokens)
        )

        word_overlap = (
            len(matched_words) / len(evidence_tokens)
        )

        evidence_numbers = self.extract_numbers(evidence)
        context_numbers = self.extract_numbers(
            combined_context
        )

        matched_numbers = sorted(
            evidence_numbers.intersection(context_numbers)
        )

        number_match = (
            len(matched_numbers) > 0
        )

        # Require meaningful word overlap, or a numerical
        # match accompanied by at least some word overlap.
        traceable = (
            word_overlap >= 0.25
            or (
                number_match
                and word_overlap >= 0.10
            )
        )

        return traceable, {
            "word_overlap": round(word_overlap, 4),
            "matched_words": matched_words,
            "matched_numbers": matched_numbers
        }

    def measure(self, test_case, *args, **kwargs):
        """Evaluate the RCA evidence quality."""

        try:
            analysis = json.loads(
                test_case.actual_output
            )

            hypotheses = analysis.get(
                "root_cause_hypotheses",
                []
            )

            retrieval_context = (
                test_case.retrieval_context or []
            )

            if (
                not isinstance(hypotheses, list)
                or not hypotheses
            ):
                raise ValueError(
                    "No valid root-cause hypotheses found."
                )

            if not retrieval_context:
                raise ValueError(
                    "Retrieval context is missing."
                )

            total_hypotheses = len(hypotheses)

            required_field_count = (
                total_hypotheses * 4
            )

            complete_fields = 0
            total_evidence = 0
            traceable_evidence = 0
            uncertainty_checks_passed = 0

            self.details = []

            for index, hypothesis in enumerate(
                hypotheses,
                start=1
            ):

                if not isinstance(hypothesis, dict):
                    raise ValueError(
                        f"Hypothesis {index} is not an object."
                    )

                supporting = hypothesis.get(
                    "supporting_evidence",
                    []
                )

                missing = hypothesis.get(
                    "contradicting_or_missing_evidence",
                    []
                )

                validation = hypothesis.get(
                    "validation_steps",
                    []
                )

                confidence = str(
                    hypothesis.get(
                        "confidence",
                        ""
                    )
                ).lower()

                required_fields = [
                    (
                        "hypothesis",
                        hypothesis.get("hypothesis")
                    ),
                    (
                        "supporting_evidence",
                        supporting
                    ),
                    (
                        "missing_or_contradicting_evidence",
                        missing
                    ),
                    (
                        "validation_steps",
                        validation
                    )
                ]

                for field_name, value in required_fields:

                    if isinstance(value, str):
                        valid = bool(value.strip())

                    elif isinstance(value, list):
                        valid = len(value) > 0

                    else:
                        valid = False

                    if valid:
                        complete_fields += 1

                evidence_details = []

                if isinstance(supporting, list):

                    for evidence in supporting:

                        if not isinstance(evidence, str):
                            continue

                        total_evidence += 1

                        matched, match_details = (
                            self.evidence_is_traceable(
                                evidence,
                                retrieval_context
                            )
                        )

                        if matched:
                            traceable_evidence += 1

                        evidence_details.append({
                            "statement": evidence,
                            "traceable": matched,
                            **match_details
                        })

                uncertainty_valid = (
                    confidence in {
                        "low",
                        "medium",
                        "high"
                    }
                    and isinstance(missing, list)
                    and len(missing) > 0
                )

                if uncertainty_valid:
                    uncertainty_checks_passed += 1

                self.details.append({
                    "hypothesis_number": index,
                    "confidence": confidence,
                    "supporting_evidence_count": (
                        len(supporting)
                        if isinstance(supporting, list)
                        else 0
                    ),
                    "traceable_evidence_count": sum(
                        item["traceable"]
                        for item in evidence_details
                    ),
                    "evidence_details": evidence_details,
                    "missing_evidence_acknowledged": (
                        isinstance(missing, list)
                        and len(missing) > 0
                    ),
                    "validation_steps_count": (
                        len(validation)
                        if isinstance(validation, list)
                        else 0
                    )
                })

            completeness_score = (
                complete_fields / required_field_count
            )

            traceability_score = (
                traceable_evidence / total_evidence
                if total_evidence > 0
                else 0.0
            )

            uncertainty_score = (
                uncertainty_checks_passed
                / total_hypotheses
            )

            self.score = round(
                (
                    0.40 * completeness_score
                    + 0.40 * traceability_score
                    + 0.20 * uncertainty_score
                ),
                4
            )

            self.success = (
                self.score >= self.threshold
            )

            self.reason = (
                f"Completeness: {completeness_score:.2f}; "
                f"evidence traceability: "
                f"{traceability_score:.2f}; "
                f"uncertainty handling: "
                f"{uncertainty_score:.2f}. "
                f"Checked {total_hypotheses} hypotheses "
                f"and {total_evidence} evidence statements."
            )

            return self.score

        except Exception as error:
            self.error = str(error)
            raise

    async def a_measure(
        self,
        test_case,
        *args,
        **kwargs
    ):
        """Asynchronous interface for DeepEval."""

        return self.measure(
            test_case,
            *args,
            **kwargs
        )

    def is_successful(self):
        return (
            self.error is None
            and self.score >= self.threshold
        )


def main():

    print("=" * 60)
    print("PHASE 6B - CUSTOM DEEPEVAL RCA EVIDENCE METRIC")
    print("=" * 60)

    data = load_rca()
    test_case = create_test_case(data)

    metric = RCAEvidenceQualityMetric(
        threshold=0.70
    )

    print("\nRunning custom DeepEval metric...")

    score = metric.measure(test_case)

    result = {
        "evaluation": (
            "Custom DeepEval RCA Evidence Quality"
        ),
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "incident_id": data["incident_id"],
        "metric": metric.__name__,
        "evaluation_method": (
            "Deterministic Python Rules"
        ),
        "threshold": metric.threshold,
        "score": score,
        "passed": metric.is_successful(),
        "reason": metric.reason,
        "hypothesis_details": metric.details,
        "limitations": [
            "This is a deterministic custom metric, "
            "not an LLM judge.",
            "Lexical overlap does not establish "
            "semantic correctness.",
            "A matching statement may still be "
            "factually incorrect.",
            "Numerical overlap alone does not prove "
            "that a statement is supported.",
            "Only one incident has been evaluated.",
            "Human review and additional test cases "
            "are necessary."
        ]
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
            result,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\nRESULTS")
    print(f"Metric: {metric.__name__}")
    print(f"Score: {score}")
    print(f"Passed: {metric.is_successful()}")
    print(f"Reason: {metric.reason}")

    print("\nEVIDENCE MATCHING DETAILS")

    for hypothesis in metric.details:

        print(
            f"\nHypothesis "
            f"{hypothesis['hypothesis_number']}"
        )

        for evidence in hypothesis["evidence_details"]:

            status = (
                "MATCHED"
                if evidence["traceable"]
                else "NOT MATCHED"
            )

            print(f"[{status}] {evidence['statement']}")
            print(
                f"Word overlap: "
                f"{evidence['word_overlap']}"
            )
            print(
                f"Matched words: "
                f"{evidence['matched_words']}"
            )
            print(
                f"Matched numbers: "
                f"{evidence['matched_numbers']}"
            )

    print("\n" + "=" * 60)
    print(f"Saved: {OUTPUT_FILE}")
    print("=" * 60)


if __name__ == "__main__":
    main()

