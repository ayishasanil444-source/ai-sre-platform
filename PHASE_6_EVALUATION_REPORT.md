
# Phase 6 — Model and System Evaluation

**Project:** AI SRE & DevOps Incident Resolution Platform

**Dataset:** Server Machine Dataset (SMD)

**Evaluation date:** 30 December 2026

## 1. Objectives

Evaluate the existing anomaly detection experiments, compare available
detectors, examine PatchTST generalisation, and assess the current
RCA and RAG workflow.

Phase 6 includes:

- Anomaly detection evaluation.
- Transformer model evaluation.
- Functional RCA and RAG validation.
- Deterministic RCA quality checks.
- Planned quantitative LLM-as-a-judge evaluation using DeepEval.

This report distinguishes completed experiments from blocked and
pending evaluations. It does not claim that unperformed evaluations
were completed.

## 2. Isolation Forest and POT evaluation

The existing SMD experiments cover 28 machines.

The POT sensitivity experiment reported:

| Detector/configuration | Macro point F1 | Macro event F1 |
|---|---:|---:|
| Isolation Forest | 0.1749 | 0.3933 |
| POT q=0.001 | 0.1897 | 0.6476 |
| POT q=0.005 | 0.2154 | 0.5935 |
| POT q=0.010 | 0.2118 | 0.5681 |

Findings:

- POT q=0.005 achieved the highest macro point-wise F1.
- POT q=0.001 achieved the highest macro event-adjusted F1.
- POT q=0.010 achieved higher macro point-wise recall than the other
  configurations in this sensitivity experiment.
- There is a trade-off between detecting individual anomalous points
  and detecting anomalous events.

There is no single configuration that is best for every metric.
Threshold selection should reflect the operational cost of missed
incidents versus false alerts.

These values belong to the sensitivity experiment and should not be
mixed with results from other POT configurations.

## 3. PatchTST experiment

### 3.1 Training and evaluation configuration

- Architecture: PatchTSTForPrediction
- Training machine: machine-1-1
- Input features: 38
- Context length: 64
- Prediction length: 1
- Epochs: 3
- Batch size: 64
- Learning rate: 0.0001
- Threshold percentile: 99
- Device: Apple MPS

The threshold was calibrated using a held-out normal section of the
training dataset. Test labels were used only for evaluation.

### 3.2 Fair comparison with Isolation Forest

Both methods used machine-1-1, 38 input features, an 80/20
chronological training-validation split, 99th-percentile threshold
calibration and aligned test observations.

| Metric | Isolation Forest | PatchTST |
|---|---:|---:|
| Accuracy | 85.40% | 91.73% |
| Precision | 29.96% | 55.53% |
| Recall | 40.39% | 64.14% |
| F1-score | 0.3440 | 0.5952 |
| ROC-AUC | 0.7653 | 0.9301 |
| False positives | 2,544 | 1,384 |
| False negatives | 1,606 | 966 |

PatchTST performed better on all listed metrics in this
machine-1-1 comparison.

Important qualification: PatchTST was trained previously, while
Isolation Forest was retrained for this comparison.

### 3.3 Cross-machine generalisation

The machine-1-1 PatchTST model, scaler and threshold were reused to
evaluate all 28 SMD machines.

| Metric | Result |
|---|---:|
| Machines attempted | 28 |
| Successfully evaluated | 28 |
| Failed | 0 |
| Mean accuracy | 8.65% |
| Mean precision | 5.89% |
| Mean recall | 98.67% |
| Mean F1-score | 0.0942 |
| Mean ROC-AUC | 0.5848 |
| False positives | 642,672 |
| False negatives | 976 |

The model achieved strong results on machine-1-1 but did not
generalise reliably when its scaler and threshold were reused on
other machines.

The very high recall is accompanied by an extremely high number of
false positives. This configuration is not suitable for direct
deployment across all machines.

This experiment evaluates cross-machine reuse of one model. It is
not a deployment of 28 independently trained PatchTST models.

## 4. RCA and RAG workflow validation

The existing application validation demonstrated:

- Incident details and investigation evidence retrieval.
- Statistical investigation and unusual-feature identification.
- Historical baseline comparisons and neighbouring observation
  analysis.
- LangGraph execution through four workflow stages:
  incident loading, evidence preparation, LLM RCA generation and
  report validation.
- RAG context availability in the demonstrated workflow.
- RCA hypotheses, supporting evidence, missing evidence,
  validation steps and recommended actions displayed in the
  frontend.

The Phase 4 test run previously recorded 33 passing tests.

These results demonstrate functional workflow integration.
They are not a quantitative measurement of RCA correctness,
retrieval precision, retrieval recall or hallucination rate.

## 5. Phase 6B — RCA quality evaluation

### 5.1 Evaluation sample

An actual generated RCA response was saved and evaluated:

- Incident: SMD-machine-1-1-ADE72EEA
- Machine: machine-1-1
- Severity: medium
- Anomaly score: 0.289679
- Statistical features analysed: 30
- Root-cause hypotheses: 2
- Recommended actions: 4
- Additional data requirements: 6
- Documented limitations: 5

The RCA appropriately distinguishes statistical deviations from
confirmed root causes and acknowledges that the SMD feature
indices are anonymous.

Retrieved historical incidents and runbooks are treated as
supporting context rather than proof of the current incident's
root cause.

### 5.2 Deterministic evaluation

A Python-based deterministic evaluation script was executed
against the saved Incident 55 RCA response.

The following six checks were completed:

| Check | Result |
|---|---|
| RCA completeness | Passed |
| Hypothesis quality | Passed |
| Recommended action structure | Passed |
| Evidence discipline | Passed |
| Limitations and missing information | Passed |
| Destructive action keyword screen | Passed |

**Result: 6/6 checks passed (100%).**

Results were saved to:

`evaluation/results/incident_55_deterministic_results.json`

Interpretation:

The response passed all six programmed structural and
keyword-based checks. This demonstrates that the evaluated
response contains the expected sections, hypothesis structure,
action fields and documented limitations.

The 100% result is not an RCA accuracy score. These checks
cannot independently establish factual correctness, identify
the true root cause, measure retrieval quality or guarantee
that recommendations are safe in every operational context.

Only one incident has been evaluated using this deterministic
harness so far.

### 5.3 DeepEval evaluation using a local Ollama model

DeepEval 4.3.7 was integrated into the RCA evaluation workflow.

The initial evaluation attempted to use `gpt-4o-mini` as the
LLM-as-a-judge model. All three metrics returned HTTP 429 because
the OpenAI API account had no remaining credits. No scores were
produced by that attempt.

To avoid paid API usage, a local Ollama model was configured:

- Model: `qwen2.5:3b`
- Runtime: Ollama
- Endpoint: `http://localhost:11434`
- DeepEval integration: `OllamaModel`

The following metrics were attempted:

| Metric | Result | Status |
|---|---:|---|
| Faithfulness | 1.00 | Passed |
| Answer Relevancy | Not available | Timed out after 300 seconds |
| Technical RCA Quality (GEval) | Not available | Timed out after 300 seconds |

The local evaluation completed one of the three metrics.
Answer Relevancy and GEval did not produce scores because of
execution timeouts.

Results were saved to:

`evaluation/results/incident_55_deepeval_ollama.json`

The original OpenAI API error results remain separately recorded in:

`evaluation/results/incident_55_deepeval.json`

Interpretation:

The local judge assigned a Faithfulness score of 1.00 to the
evaluated response. This is a model-generated evaluation score,
not independent proof that every RCA statement is factually
correct or supported by the evidence.

### 5.4 Custom deterministic DeepEval metric

A custom metric was implemented using DeepEval's `BaseMetric`
interface.

The metric, `RCAEvidenceQualityMetric`, evaluates three areas:

- RCA completeness.
- Evidence traceability using lightweight lexical matching
  against the available retrieval context.
- Uncertainty handling.

The metric combines these components into a weighted score.

| Component | Score |
|---|---:|
| Completeness | 1.00 |
| Evidence traceability | 0.75 |
| Uncertainty handling | 1.00 |
| Overall custom metric | 0.90 |

**Result: 0.90 — Passed.**

Results were saved to:

`evaluation/results/incident_55_custom_evidence_quality.json`

Interpretation:

The custom metric provides a repeatable, locally executable
quality check without requiring an external LLM API.

Its evidence-traceability component uses lexical overlap and
numeric anchors. It does not perform full semantic entailment
or independently verify whether a cited statement proves a
hypothesis.

Therefore, the 0.90 score is a rule-based evaluation result,
not a factual RCA accuracy score.

### 5.5 Evaluation limitations

The current RCA evaluation has the following limitations:

- Only one incident has been evaluated.
- Deterministic checks assess structure and selected wording,
  not complete semantic correctness.
- The custom evidence metric uses lexical matching and cannot
  establish full semantic support.
- The Ollama Faithfulness score is an LLM-judge estimate.
- Answer Relevancy and GEval did not complete within the
  configured timeout.
- The keyword-based safety screen is not a complete safety
  assessment.
- A labelled RCA benchmark is still needed to measure actual
  root-cause correctness.
- Quantitative RAG retrieval quality has not yet been measured.

## 6. Known limitations and follow-up work

1. PatchTST cross-machine generalisation requires improvement.
2. Machine-specific scaling and threshold calibration should be
   investigated before multi-machine deployment.
3. POT threshold selection involves a point-detection versus
   event-detection trade-off.
4. RCA and RAG need a labelled evaluation set to measure factual
   correctness, evidence relevance and recommendation quality.
5. Answer Relevancy and GEval require further evaluation with a
   practical local model configuration or a sufficiently fast
   evaluation setup.
6. System Metrics feature scaling and baseline consistency should
   be investigated, including the unusually large
   memory_rolling_mean deviation previously observed.
7. Model performance should be monitored for false alerts and
   changes in machine behaviour.
8. Deterministic RCA checks should eventually be run across a
   larger collection of incidents rather than a single sample.

## 7. Phase 6 conclusion

The existing experiments show that PatchTST can outperform
Isolation Forest on machine-1-1. However, reusing its model,
scaler and threshold across all 28 machines produces excessive
false positives.

POT offers different operating points depending on whether
point-wise or event-level detection is prioritised.

The RCA and RAG workflow has demonstrated functional integration.
For Incident 55, the deterministic RCA evaluation passed all
six programmed checks. The custom deterministic DeepEval metric
returned 0.90, and local Ollama-based DeepEval Faithfulness
returned 1.00.

These scores must be interpreted within their limitations:
the custom metric uses lexical evidence matching, the
Faithfulness score is generated by a local LLM judge, and
only one incident has been evaluated.

Answer Relevancy and GEval remain incomplete because they
timed out. A larger labelled incident dataset and stronger
semantic evaluation are still required to establish actual
RCA correctness and retrieval quality.

Phase 6 therefore demonstrates model evaluation, functional
system validation and initial RCA quality evaluation. It does
not establish production readiness.
