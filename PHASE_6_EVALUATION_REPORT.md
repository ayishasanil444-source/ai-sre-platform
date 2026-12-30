# Phase 6 — Model and System Evaluation

**Project:** AI SRE & DevOps Incident Resolution Platform

**Dataset:** Server Machine Dataset (SMD)

**Evaluation date:** 30 December 2026

## 1. Objectives

Evaluate the existing anomaly detection experiments, compare available
detectors, examine PatchTST generalisation, and document the current
RCA and RAG workflow validation.

This report records existing experiments. It does not claim that
unperformed experiments or evaluations were completed.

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

## 5. Known limitations and follow-up work

1. PatchTST cross-machine generalisation requires improvement.
2. Machine-specific scaling and threshold calibration should be
   investigated before multi-machine deployment.
3. POT threshold selection involves a point-detection versus
   event-detection trade-off.
4. RCA and RAG need a labelled evaluation set to measure factual
   correctness, evidence relevance and recommendation quality.
5. System Metrics feature scaling and baseline consistency should
   be investigated, including the unusually large
   memory_rolling_mean deviation previously observed.
6. Model performance should be monitored for false alerts and
   changes in machine behaviour.

## 6. Phase 6 conclusion

The existing experiments show that PatchTST can outperform
Isolation Forest on machine-1-1. However, reusing its model,
scaler and threshold across all 28 machines produces excessive
false positives.

POT offers different operating points depending on whether
point-wise or event-level detection is prioritised.

The RCA and RAG workflow has demonstrated functional integration,
but quantitative RCA and retrieval quality remain future
evaluation tasks.

The results and limitations are documented without claiming
unverified production readiness.
