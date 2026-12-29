
import { useEffect, useState } from "react";

import {
  generateIncidentRCA,
  getIncidents,
  getIncidentInvestigation,
  runLangGraphInvestigation,
  type Incident,
  type InvestigationResponse,
  type RCAResponse,
  type LangGraphInvestigationResponse,
} from "../services/api";

function RCAWorkspace() {
  const [incidents, setIncidents] = useState<Incident[]>([]);
  const [selectedIncidentId, setSelectedIncidentId] =
    useState<number | "">("");

  const [investigation, setInvestigation] =
    useState<InvestigationResponse | null>(null);

  const [result, setResult] = useState<RCAResponse | null>(null);

  const [langGraphResult, setLangGraphResult] =
    useState<LangGraphInvestigationResponse | null>(null);

  const [loadingIncidents, setLoadingIncidents] = useState(true);
  const [generating, setGenerating] = useState(false);
  const [runningLangGraph, setRunningLangGraph] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // --------------------------------------------------
  // LOAD ALL INCIDENTS
  // --------------------------------------------------

  useEffect(() => {
    let cancelled = false;

    async function loadIncidents() {
      try {
        setLoadingIncidents(true);
        setError(null);

        const data = await getIncidents();

        // Include SMD, System Metrics and legacy incidents.
        if (!cancelled) {
          setIncidents(data);

          if (data.length > 0) {
            setSelectedIncidentId(data[0].id);
          }
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : "Unable to load incidents."
          );
        }
      } finally {
        if (!cancelled) {
          setLoadingIncidents(false);
        }
      }
    }

    loadIncidents();

    return () => {
      cancelled = true;
    };
  }, []);

  const selectedIncident = incidents.find(
    (incident) => incident.id === selectedIncidentId
  );

  // --------------------------------------------------
  // GENERATE STATISTICAL INVESTIGATION AND AI RCA
  // --------------------------------------------------

  async function handleGenerateRCA() {
    if (selectedIncidentId === "") {
      setError("Please select an incident first.");
      return;
    }

    try {
      setGenerating(true);
      setError(null);

      setResult(null);
      setInvestigation(null);

      const [investigationData, rcaData] = await Promise.all([
        getIncidentInvestigation(selectedIncidentId),
        generateIncidentRCA(selectedIncidentId),
      ]);

      setInvestigation(investigationData);
      setResult(rcaData);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to generate root cause analysis."
      );
    } finally {
      setGenerating(false);
    }
  }

  // --------------------------------------------------
  // RUN LANGGRAPH INVESTIGATION
  // --------------------------------------------------

  async function handleRunLangGraph() {
    if (selectedIncidentId === "") {
      setError("Please select an incident first.");
      return;
    }

    try {
      setRunningLangGraph(true);
      setError(null);
      setLangGraphResult(null);

      const data = await runLangGraphInvestigation(
        selectedIncidentId
      );

      setLangGraphResult(data);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to run LangGraph investigation."
      );
    } finally {
      setRunningLangGraph(false);
    }
  }

  // --------------------------------------------------
  // STYLES
  // --------------------------------------------------

  const cardStyle: React.CSSProperties = {
    background: "#111c30",
    border: "1px solid #263449",
    borderRadius: "12px",
    padding: "22px",
    marginTop: "20px",
  };

  const mutedStyle: React.CSSProperties = {
    color: "#94a3b8",
    lineHeight: 1.7,
  };

  const headingStyle: React.CSSProperties = {
    color: "#e2e8f0",
    marginBottom: "14px",
  };

  const tableCellStyle: React.CSSProperties = {
    padding: "12px",
    textAlign: "left",
    borderBottom: "1px solid #263449",
    color: "#cbd5e1",
    fontSize: "13px",
  };

  const buttonStyle: React.CSSProperties = {
    padding: "13px 22px",
    color: "#ffffff",
    border: "none",
    borderRadius: "8px",
    fontWeight: 600,
    cursor: "pointer",
    marginTop: "18px",
  };

  function getConfidenceColor(confidence: string) {
    if (confidence === "high") return "#4ade80";
    if (confidence === "medium") return "#fbbf24";
    return "#f87171";
  }

  function getPriorityColor(priority: string) {
    if (priority === "P1") return "#f87171";
    if (priority === "P2") return "#fbbf24";
    return "#4ade80";
  }

  function renderList(items: string[], emptyMessage: string) {
    if (!items || items.length === 0) {
      return <p style={mutedStyle}>{emptyMessage}</p>;
    }

    return (
      <ul style={{ color: "#cbd5e1", lineHeight: 1.9 }}>
        {items.map((item, index) => (
          <li key={`${index}-${item}`}>{item}</li>
        ))}
      </ul>
    );
  }

  // --------------------------------------------------
  // PAGE
  // --------------------------------------------------

  return (
    <section className="dashboard-content">
      <div style={{ marginBottom: "24px" }}>
        <h1 style={{ color: "#f1f5f9" }}>
          AI Root Cause Analysis
        </h1>

        <p style={mutedStyle}>
          Investigate infrastructure incidents using statistical
          anomaly analysis, AI-assisted RCA and LangGraph workflows.
        </p>
      </div>

      {/* ERROR */}
      {error && (
        <div
          style={{
            ...cardStyle,
            borderColor: "#991b1b",
            background: "rgba(127, 29, 29, 0.15)",
          }}
        >
          <strong style={{ color: "#f87171" }}>
            Investigation Error
          </strong>
          <p style={{ color: "#fecaca", marginTop: "8px" }}>
            {error}
          </p>
        </div>
      )}

      {/* INCIDENT SELECTION */}
      <div style={cardStyle}>
        <h2 style={headingStyle}>Select Incident</h2>

        {loadingIncidents ? (
          <p style={mutedStyle}>Loading incidents...</p>
        ) : incidents.length === 0 ? (
          <p style={mutedStyle}>
            No incidents are currently available.
          </p>
        ) : (
          <>
            <select
              value={selectedIncidentId}
              onChange={(event) => {
                setSelectedIncidentId(Number(event.target.value));
                setInvestigation(null);
                setResult(null);
                setLangGraphResult(null);
                setError(null);
              }}
              style={{
                width: "100%",
                padding: "13px",
                borderRadius: "8px",
                border: "1px solid #334155",
                background: "#0f172a",
                color: "#e2e8f0",
              }}
            >
              {incidents.map((incident) => (
                <option key={incident.id} value={incident.id}>
                  {incident.incident_id} — {incident.severity} —{" "}
                  {incident.status}
                </option>
              ))}
            </select>

            {selectedIncident && (
              <div style={{ marginTop: "18px" }}>
                <p style={mutedStyle}>
                  Incident ID: {selectedIncident.incident_id}
                </p>
                <p style={mutedStyle}>
                  Severity: {selectedIncident.severity}
                </p>
                <p style={mutedStyle}>
                  Anomaly Score:{" "}
                  {selectedIncident.anomaly_score.toFixed(4)}
                </p>
                <p style={mutedStyle}>
                  Status: {selectedIncident.status}
                </p>
              </div>
            )}

            <button
              type="button"
              onClick={handleGenerateRCA}
              disabled={generating || selectedIncidentId === ""}
              style={{
                ...buttonStyle,
                background: generating ? "#475569" : "#0284c7",
                cursor: generating ? "not-allowed" : "pointer",
              }}
            >
              {generating
                ? "Generating Analysis..."
                : "Generate Statistical Investigation and AI RCA"}
            </button>
          </>
        )}
      </div>

      {/* STATISTICAL INVESTIGATION */}
      {investigation && (
        <div style={cardStyle}>
          <h2 style={headingStyle}>
            Statistical Investigation
          </h2>

          <p style={mutedStyle}>
            Incident: {investigation.incident_id}
          </p>

          <p style={mutedStyle}>
            Features analysed: {investigation.features_analysed}
          </p>

          <p style={mutedStyle}>
            Training baseline: {investigation.training_baseline_source}
          </p>

          <p style={mutedStyle}>
            Anomaly score: {investigation.anomaly_score}
          </p>

          <h3 style={{ ...headingStyle, marginTop: "24px" }}>
            Unusual Features
          </h3>

          <div style={{ overflowX: "auto" }}>
            <table
              style={{
                width: "100%",
                borderCollapse: "collapse",
              }}
            >
              <thead>
                <tr>
                  {[
                    "Feature",
                    "Value",
                    "Training Mean",
                    "Training Std",
                    "Z-Score",
                    "Deviation",
                    "Assessment",
                  ].map((heading) => (
                    <th
                      key={heading}
                      style={{
                        ...tableCellStyle,
                        color: "#38bdf8",
                      }}
                    >
                      {heading}
                    </th>
                  ))}
                </tr>
              </thead>

              <tbody>
                {investigation.top_10_unusual_features.map(
                  (feature) => {
                    const unusual =
                      feature.absolute_deviation >= 3;

                    return (
                      <tr key={feature.feature_index}>
                        <td style={tableCellStyle}>
                          {feature.feature_index}
                        </td>

                        <td style={tableCellStyle}>
                          {feature.feature_value.toFixed(4)}
                        </td>

                        <td style={tableCellStyle}>
                          {feature.training_mean.toFixed(4)}
                        </td>

                        <td style={tableCellStyle}>
                          {feature.training_std.toFixed(4)}
                        </td>

                        <td style={tableCellStyle}>
                          {feature.z_score.toFixed(3)}
                        </td>

                        <td style={tableCellStyle}>
                          {feature.absolute_deviation.toFixed(3)}σ
                        </td>

                        <td style={tableCellStyle}>
                          <span
                            style={{
                              color: unusual ? "#fbbf24" : "#4ade80",
                              fontWeight: 600,
                            }}
                          >
                            {unusual ? "Unusual" : "Within range"}
                          </span>
                        </td>
                      </tr>
                    );
                  }
                )}
              </tbody>
            </table>
          </div>

          {investigation.safeguarded_features.length > 0 && (
            <p style={{ ...mutedStyle, marginTop: "18px" }}>
              Numerical safeguard applied to feature indices:{" "}
              {investigation.safeguarded_features.join(", ")}.
            </p>
          )}

          <p style={{ ...mutedStyle, marginTop: "14px" }}>
            A Z-score measures deviation from a training baseline.
            It does not establish an operational root cause.
          </p>
        </div>
      )}

      {/* AI RCA RESULTS */}
      {result && (
        <>
          <div style={cardStyle}>
            <span
              style={{
                color: "#4ade80",
                fontSize: "12px",
                fontWeight: 700,
              }}
            >
              ANALYSIS GENERATED
            </span>

            <h2 style={{ ...headingStyle, marginTop: "12px" }}>
              Executive Summary
            </h2>

            <p style={{ color: "#cbd5e1", lineHeight: 1.8 }}>
              {result.analysis.executive_summary}
            </p>

            <div style={{ marginTop: "20px" }}>
              <p style={mutedStyle}>Incident Assessment</p>
              <p style={{ color: "#e2e8f0", lineHeight: 1.8 }}>
                {result.analysis.incident_assessment}
              </p>
            </div>

            <p style={{ ...mutedStyle, marginTop: "18px" }}>
              AI model: {result.model}
            </p>
          </div>

          {/* ROOT CAUSE HYPOTHESES */}
          <div style={cardStyle}>
            <h2 style={headingStyle}>Root Cause Hypotheses</h2>

            <p style={mutedStyle}>
              These are possible explanations, not confirmed root causes.
            </p>

            {result.analysis.root_cause_hypotheses.length === 0 ? (
              <p style={mutedStyle}>
                No hypotheses were returned by the AI.
              </p>
            ) : (
              result.analysis.root_cause_hypotheses.map(
                (hypothesis, index) => (
                  <div
                    key={`${index}-${hypothesis.hypothesis}`}
                    style={{
                      background: "#0f172a",
                      border: "1px solid #334155",
                      borderRadius: "10px",
                      padding: "20px",
                      marginTop: "18px",
                    }}
                  >
                    <h3 style={{ color: "#38bdf8" }}>
                      Hypothesis {index + 1}
                    </h3>

                    <span
                      style={{
                        color: getConfidenceColor(hypothesis.confidence),
                        fontWeight: 700,
                        textTransform: "capitalize",
                      }}
                    >
                      {hypothesis.confidence} confidence
                    </span>

                    <p
                      style={{
                        color: "#e2e8f0",
                        lineHeight: 1.7,
                        marginTop: "14px",
                      }}
                    >
                      {hypothesis.hypothesis}
                    </p>

                    <h4 style={{ marginTop: "20px", color: "#e2e8f0" }}>
                      Supporting Evidence
                    </h4>

                    {renderList(
                      hypothesis.supporting_evidence,
                      "No supporting evidence supplied."
                    )}

                    <h4 style={{ marginTop: "20px", color: "#e2e8f0" }}>
                      Missing or Contradicting Evidence
                    </h4>

                    {renderList(
                      hypothesis.contradicting_or_missing_evidence,
                      "No missing evidence specified."
                    )}

                    <h4 style={{ marginTop: "20px", color: "#e2e8f0" }}>
                      Validation Steps
                    </h4>

                    {renderList(
                      hypothesis.validation_steps,
                      "No validation steps supplied."
                    )}
                  </div>
                )
              )
            )}
          </div>

          {/* RECOMMENDED ACTIONS */}
          <div style={cardStyle}>
            <h2 style={headingStyle}>Recommended Actions</h2>

            <p style={mutedStyle}>
              Diagnostic recommendations only. No remediation has
              been executed.
            </p>

            {result.analysis.recommended_actions.length === 0 ? (
              <p style={mutedStyle}>
                No recommended actions were returned.
              </p>
            ) : (
              result.analysis.recommended_actions.map(
                (action, index) => (
                  <div
                    key={`${index}-${action.action}`}
                    style={{
                      background: "#0f172a",
                      border: "1px solid #334155",
                      borderRadius: "10px",
                      padding: "18px",
                      marginTop: "16px",
                    }}
                  >
                    <strong
                      style={{
                        color: getPriorityColor(action.priority),
                      }}
                    >
                      {action.priority}
                    </strong>

                    <span style={{ ...mutedStyle, marginLeft: "16px" }}>
                      Risk: {action.risk}
                    </span>

                    <h3 style={{ color: "#e2e8f0", marginTop: "12px" }}>
                      {action.action}
                    </h3>

                    <p style={{ ...mutedStyle, marginTop: "10px" }}>
                      {action.reason}
                    </p>
                  </div>
                )
              )
            )}
          </div>

          {/* ADDITIONAL DATA */}
          <div style={cardStyle}>
            <h2 style={headingStyle}>Additional Data Needed</h2>

            {renderList(
              result.analysis.additional_data_needed,
              "No additional data requirements specified."
            )}
          </div>

          {/* LIMITATIONS */}
          <div style={cardStyle}>
            <h2 style={headingStyle}>Analysis Limitations</h2>

            {renderList(
              result.analysis.limitations,
              "No limitations specified."
            )}
          </div>

          {/* SAFETY NOTICE */}
          <div
            style={{
              ...cardStyle,
              borderColor: "#92400e",
              background: "rgba(180, 83, 9, 0.08)",
            }}
          >
            <h3 style={{ color: "#fbbf24" }}>
              Important Safety Notice
            </h3>

            <p style={{ color: "#cbd5e1", lineHeight: 1.8 }}>
              {result.safety_note}
            </p>
          </div>
        </>
      )}

      {/* LANGGRAPH INVESTIGATION */}
      <div style={cardStyle}>
        <h2 style={headingStyle}>
          LangGraph Multi-Step Investigation
        </h2>

        <p style={mutedStyle}>
          Run the multi-step investigation workflow using the
          selected incident.
        </p>

        <button
          type="button"
          onClick={handleRunLangGraph}
          disabled={
            runningLangGraph ||
            loadingIncidents ||
            selectedIncidentId === ""
          }
          style={{
            ...buttonStyle,
            background: runningLangGraph ? "#475569" : "#7c3aed",
            cursor: runningLangGraph ? "not-allowed" : "pointer",
          }}
        >
          {runningLangGraph
            ? "Running LangGraph..."
            : "Run LangGraph Investigation"}
        </button>

        {langGraphResult && (
          <div style={{ marginTop: "24px" }}>
            <span
              style={{
                color: "#4ade80",
                fontWeight: 700,
              }}
            >
              WORKFLOW COMPLETED
            </span>

            <p style={{ ...mutedStyle, marginTop: "12px" }}>
              Workflow: {langGraphResult.workflow}
            </p>

            <p style={mutedStyle}>
              Incident: {langGraphResult.incident_id}
            </p>

            <h3 style={{ ...headingStyle, marginTop: "24px" }}>
              Completed Workflow Steps
            </h3>

            {langGraphResult.completed_steps.length > 0 ? (
              <ol style={{ color: "#cbd5e1", lineHeight: 2 }}>
                {langGraphResult.completed_steps.map(
                  (step, index) => (
                    <li key={`${index}-${step}`}>{step}</li>
                  )
                )}
              </ol>
            ) : (
              <p style={mutedStyle}>
                No completed steps were returned.
              </p>
            )}

            {(
              [
                ["Investigation Evidence", langGraphResult.evidence],
                ["RAG Context", langGraphResult.rag_context],
                ["LangGraph RCA", langGraphResult.rca],
              ] as [string, unknown][]
            ).map(([heading, data]) => (
              <div key={heading} style={{ marginTop: "22px" }}>
                <h3 style={headingStyle}>{heading}</h3>

                <pre
                  style={{
                    background: "#0b1220",
                    color: "#cbd5e1",
                    padding: "16px",
                    borderRadius: "8px",
                    overflowX: "auto",
                    whiteSpace: "pre-wrap",
                    overflowWrap: "anywhere",
                    fontSize: "12px",
                    lineHeight: 1.6,
                  }}
                >
                  {JSON.stringify(data, null, 2)}
                </pre>
              </div>
            ))}

            <div
              style={{
                marginTop: "20px",
                padding: "16px",
                border: "1px solid #92400e",
                borderRadius: "8px",
                background: "rgba(180, 83, 9, 0.08)",
              }}
            >
              <strong style={{ color: "#fbbf24" }}>
                Safety Notice
              </strong>

              <p style={{ ...mutedStyle, marginTop: "8px" }}>
                {langGraphResult.safety_note}
              </p>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}

export default RCAWorkspace;
