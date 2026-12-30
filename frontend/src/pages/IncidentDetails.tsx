import { useEffect, useState } from "react";

import {
  getIncidentById,
  getIncidentStatusHistory,
  updateIncidentStatus,
  type Incident,
  type IncidentStatus,
  type IncidentStatusHistoryRecord,
} from "../services/api";

import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
   LineChart,
  Line,
  Legend,
  ReferenceLine,
  ReferenceDot,
} from "recharts";

type IncidentDetailsProps = {
  incidentId: number;
  onBack: () => void;
};

type InvestigationFeature = {
  feature_index: number;
  feature_name?: string;
  original_smd_column?: number;
  feature_value: number;
  training_mean: number;
  training_std: number;
  z_score: number;
  absolute_deviation: number;
  indicator?: string;
  std_safeguarded: boolean;
};

type RootCauseSupportingFeature = {
  feature_name: string;
  feature_value: number;
  z_score: number;
  absolute_deviation: number;
};

type RootCauseHypothesis = {
  hypothesis: string;
  description: string;
  confidence: string;
  confidence_basis: string;
  supporting_features: RootCauseSupportingFeature[];
  evidence_count: number;
  status: string;
};

type HypothesisSummary = {
  total_hypotheses: number;
  high_confidence_hypotheses?: number;
  moderate_confidence_hypotheses?: number;
  message: string;
  status: string;
};

type TimelinePoint = {
  observation_index: number;
  feature_value: number;
  anomaly_score: number;
  pot_threshold: number;
  is_anomaly: boolean;
  incident_db_id: number | null;
};

type IncidentTimelineResponse = {
  incident_db_id: number;
  incident_id: string;
  dataset_id: string;
  machine_id: string;
  event_start_index: number;
  event_end_index: number;
  peak_observation_index: number;
  anomalous_observations: number;
  window_before_after: number;
  selected_feature_index: number;
  selected_original_smd_column: number;
  observations_returned: number;
  timeline: TimelinePoint[];
};

type InvestigationResponse = {
  incident_id: string;
  incident_db_id: number;
  severity: string;
  anomaly_score: number;
  features_analysed: number;
  top_10_unusual_features: InvestigationFeature[];
  unusual_features?: InvestigationFeature[];
  all_features: InvestigationFeature[];
  safeguarded_features?: number[];
  investigation_note: string;

  // AI Root Cause Analysis
  root_cause_hypotheses?: RootCauseHypothesis[];
  hypothesis_summary?: HypothesisSummary;
};

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

function IncidentDetails({
  incidentId,
  onBack,
}: IncidentDetailsProps) {
  const [incident, setIncident] = useState<Incident | null>(null);

  const [investigation, setInvestigation] =
    useState<InvestigationResponse | null>(null);

  const [timeline, setTimeline] =
    useState<IncidentTimelineResponse | null>(null);

  const [timelineLoading, setTimelineLoading] = useState(false);
  const [timelineError, setTimelineError] = useState<string | null>(null);

  const [loading, setLoading] = useState(true);
  const [investigationLoading, setInvestigationLoading] = useState(true);

  const [error, setError] = useState<string | null>(null);

  const [investigationError, setInvestigationError] =
    useState<string | null>(null);

  const [selectedStatus, setSelectedStatus] =
    useState<IncidentStatus>("open");

  const [updatingStatus, setUpdatingStatus] = useState(false);

  const [statusMessage, setStatusMessage] =
    useState<string | null>(null);

  const [statusError, setStatusError] =
    useState<string | null>(null);

  const [resolutionNotes, setResolutionNotes] = useState("");

  const [statusHistory, setStatusHistory] = useState<
    IncidentStatusHistoryRecord[]
  >([]);

  const [historyLoading, setHistoryLoading] = useState(true);

  const [historyError, setHistoryError] = useState<string | null>(null);

  // 1. Fetch incident information

  useEffect(() => {
    let cancelled = false;

    async function fetchIncident() {
      try {
        setLoading(true);
        setError(null);
        setIncident(null);
        setInvestigation(null);

        const data = await getIncidentById(incidentId);

        if (!cancelled) {
          setIncident(data);
          setSelectedStatus(data.status as IncidentStatus);
          setResolutionNotes(data.resolution_notes ?? "");
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : "Unable to load incident details"
          );
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    fetchIncident();

    return () => {
      cancelled = true;
    };
  }, [incidentId]);

  // 2. Fetch the correct AI investigation report

  useEffect(() => {
    if (!incident || incident.id !== incidentId) {
      return;
    }

    const currentIncident = incident;

    let cancelled = false;

    async function fetchInvestigation() {
      try {
        setInvestigationLoading(true);
        setInvestigationError(null);
        setInvestigation(null);

        const isSystemMetrics =
          currentIncident.incident_id.startsWith("SYS-");

        const endpoint = isSystemMetrics
          ? `${API_BASE_URL}/system-metrics/incidents/${incidentId}/investigation`
          : `${API_BASE_URL}/incidents/${incidentId}/investigation`;

        const response = await fetch(endpoint);

        if (!response.ok) {
          const errorData = await response.json().catch(() => null);

          throw new Error(
            errorData?.detail || "Unable to load investigation"
          );
        }

        const data: InvestigationResponse = await response.json();

        if (!cancelled) {
          setInvestigation(data);
        }
      } catch (err) {
        if (!cancelled) {
          setInvestigationError(
            err instanceof Error
              ? err.message
              : "Unable to load investigation report"
          );
        }
      } finally {
        if (!cancelled) {
          setInvestigationLoading(false);
        }
      }
    }

    fetchInvestigation();

    return () => {
      cancelled = true;
    };
  }, [incident, incidentId]);

  // 3. Fetch persisted SMD observations around this incident.

  // 3. Fetch persisted SMD observations around this incident.

useEffect(() => {
  if (
    !incident ||
    incident.id !== incidentId ||
    incident.incident_id.startsWith("SYS-")
  ) {
    return;
  }

  let cancelled = false;

  async function fetchTimeline() {
    try {
      setTimelineLoading(true);
      setTimelineError(null);
      setTimeline(null);

      const response = await fetch(
        `${API_BASE_URL}/incidents/${incidentId}/timeline?window=50&feature_index=0`
      );

      const data = await response.json().catch(() => null);

      if (!response.ok) {
        throw new Error(
          data?.detail || "Unable to load incident timeline."
        );
      }

      if (!cancelled) {
        setTimeline(data as IncidentTimelineResponse);
      }
    } catch (err) {
      if (!cancelled) {
        setTimelineError(
          err instanceof Error
            ? err.message
            : "Unable to load incident timeline."
        );
      }
    } finally {
      if (!cancelled) {
        setTimelineLoading(false);
      }
    }
  }

  // Defer state updates until after the effect has completed.
  Promise.resolve().then(() => {
    if (!cancelled) {
      fetchTimeline();
    }
  });

  return () => {
    cancelled = true;
  };
}, [incident, incidentId]);

  // 4. Fetch incident status history

  useEffect(() => {
    let cancelled = false;

    async function fetchStatusHistory() {
      try {
        setHistoryLoading(true);
        setHistoryError(null);

        const response = await getIncidentStatusHistory(incidentId);

        if (!cancelled) {
          setStatusHistory(response.history);
        }
      } catch (err) {
        if (!cancelled) {
          setHistoryError(
            err instanceof Error
              ? err.message
              : "Unable to load incident status history"
          );
        }
      } finally {
        if (!cancelled) {
          setHistoryLoading(false);
        }
      }
    }

    fetchStatusHistory();

    return () => {
      cancelled = true;
    };
  }, [incidentId]);

  // 5. Update incident status

  async function handleStatusUpdate() {
    if (!incident) {
      return;
    }

    if (
      selectedStatus === "resolved" &&
      !resolutionNotes.trim()
    ) {
      setStatusError(
        "Please enter resolution notes before resolving this incident."
      );

      setStatusMessage(null);
      return;
    }

    if (selectedStatus === incident.status) {
      setStatusMessage("Incident already has this status.");
      setStatusError(null);
      return;
    }

    try {
      setUpdatingStatus(true);
      setStatusMessage(null);
      setStatusError(null);

      await updateIncidentStatus(
        incidentId,
        selectedStatus,
        selectedStatus === "resolved"
          ? resolutionNotes.trim()
          : undefined
      );

      const updatedIncident = await getIncidentById(incidentId);

      setIncident(updatedIncident);
      setSelectedStatus(updatedIncident.status as IncidentStatus);

      setResolutionNotes(updatedIncident.resolution_notes ?? "");

      const updatedHistory =
        await getIncidentStatusHistory(incidentId);

      setStatusHistory(updatedHistory.history);
      setHistoryError(null);

      setStatusMessage(
        `Incident status successfully updated to ${updatedIncident.status}.`
      );
    } catch (err) {
      setStatusError(
        err instanceof Error
          ? err.message
          : "Unable to update incident status."
      );
    } finally {
      setUpdatingStatus(false);
    }
  }

  // 6. Loading and error states

  if (loading) {
    return (
      <div className="incident-details-page">
        <p>Loading incident details...</p>
      </div>
    );
  }

  if (error || !incident) {
    return (
      <div className="incident-details-page">
        <button className="back-button" onClick={onBack}>
          ← Back to Dashboard
        </button>

        <p>{error || "Incident not found"}</p>
      </div>
    );
  }

  // 7. Determine incident type

  const isSystemMetrics =
    incident.incident_id.startsWith("SYS-");

  const incidentType = isSystemMetrics
    ? "System Metrics"
    : "Server Machine Dataset (SMD)";

  // 8. Severity colours

  const severityColor: Record<string, string> = {
    critical: "#ef4444",
    high: "#f97316",
    medium: "#f59e0b",
    low: "#22c55e",
  };

  // 9. Investigation chart data

  const chartData =
    investigation?.top_10_unusual_features.map((feature) => ({
      name:
        feature.feature_name ||
        `Feature ${feature.feature_index}`,
      deviation: feature.absolute_deviation,
      featureIndex: feature.feature_index,
    })) || [];

  const highestDeviation = investigation?.all_features[0];

  // 10. Calculate actual unusual feature count

  const unusualFeatureCount = investigation
    ? isSystemMetrics
      ? investigation.unusual_features?.length ??
        investigation.all_features.filter(
          (feature) => feature.absolute_deviation >= 2
        ).length
      : investigation.all_features.filter(
          (feature) => feature.absolute_deviation >= 2
        ).length
    : 0;

  // 11. Page styles

  const sectionStyle: React.CSSProperties = {
    background: "#111c2e",
    border: "1px solid #263449",
    borderRadius: "12px",
    padding: "24px",
    marginTop: "24px",
  };

  const cardStyle: React.CSSProperties = {
    background: "#111c2e",
    border: "1px solid #263449",
    borderRadius: "12px",
    padding: "20px",
  };

  // 12. Render page

  return (
    <div className="incident-details-page">

      <button className="back-button" onClick={onBack}>
        ← Back to Dashboard
      </button>

      {/* Incident header */}

      <div className="incident-details-header">
        <div>
          <h1>Incident Details</h1>

          <p>
            Incident information and AI-powered investigation
          </p>
        </div>

        <span
          className="severity-badge"
          style={{
            backgroundColor:
              severityColor[incident.severity.toLowerCase()] ||
              "#475569",
            color: "#ffffff",
          }}
        >
          {incident.severity}
        </span>
      </div>

      {/* Incident summary */}

      <div className="incident-info-grid">

        <div className="detail-card">
          <p>Incident ID</p>
          <h2>{incident.incident_id}</h2>
        </div>

        <div className="detail-card">
          <p>Database ID</p>
          <h2>{incident.id}</h2>
        </div>

        <div className="detail-card">
          <p>Anomaly Score</p>
          <h2>{incident.anomaly_score.toFixed(6)}</h2>
        </div>

        <div className="detail-card">
          <p>Current Status</p>
          <h2>{incident.status}</h2>
        </div>

      </div>

      {/* Incident information */}

      <div className="incident-information-card">

        <h2>Incident Information</h2>

        <div className="detail-row">
          <span>Incident Reference</span>
          <strong>{incident.incident_id}</strong>
        </div>

        <div className="detail-row">
          <span>Incident Type</span>
          <strong>{incidentType}</strong>
        </div>

        <div className="detail-row">
          <span>Severity</span>
          <strong>{incident.severity}</strong>
        </div>

        <div className="detail-row">
          <span>Status</span>
          <strong>{incident.status}</strong>
        </div>

        <div className="detail-row">
          <span>Anomaly Score</span>
          <strong>{incident.anomaly_score.toFixed(6)}</strong>
        </div>

        <div className="detail-row">
          <span>Created At</span>
          <strong>
            {new Date(incident.created_at).toLocaleString()}
          </strong>
        </div>

      </div>

      {/* Persisted SMD observation timeline */}

      {!isSystemMetrics && (
        <div style={sectionStyle}>

          <h2>Incident Observation Timeline</h2>

          <p style={{ color: "#94a3b8" }}>
            Stored observations surrounding this event. The chart
            shows model feature 0; anomaly markers identify
            observations classified by the machine-specific POT detector.
          </p>

          {timelineLoading && (
            <p style={{ color: "#94a3b8" }}>
              Loading observation timeline...
            </p>
          )}

          {!timelineLoading && timelineError && (
            <p style={{ color: "#f87171" }}>
              {timelineError}
            </p>
          )}

          {!timelineLoading && timeline && (
            <>

              <div
                style={{
                  display: "flex",
                  flexWrap: "wrap",
                  gap: "18px",
                  color: "#cbd5e1",
                  margin: "16px 0",
                }}
              >

                <span>
                  Machine: <strong>{timeline.machine_id}</strong>
                </span>

                <span>
                  Event range:{" "}
                  <strong>
                    {timeline.event_start_index}–
                    {timeline.event_end_index}
                  </strong>
                </span>

                <span>
                  Anomalous observations:{" "}
                  <strong>{timeline.anomalous_observations}</strong>
                </span>

                <span>
                  Peak observation:{" "}
                  <strong>{timeline.peak_observation_index}</strong>
                </span>

                <span>
                  Feature:{" "}
                  <strong>
                    {timeline.selected_feature_index}
                    {" "}
                    (original column{" "}
                    {timeline.selected_original_smd_column})
                  </strong>
                </span>

              </div>

              <div style={{ width: "100%", height: 340 }}>

                <ResponsiveContainer width="100%" height="100%">

                  <LineChart
                    data={timeline.timeline}
                    margin={{
                      top: 12,
                      right: 20,
                      left: 8,
                      bottom: 12,
                    }}
                  >

                    <CartesianGrid
                      strokeDasharray="3 3"
                      stroke="#263449"
                    />

                    <XAxis
                      dataKey="observation_index"
                      stroke="#94a3b8"
                    />

                    <YAxis
                      yAxisId="feature"
                      stroke="#38bdf8"
                    />

                    <YAxis
                      yAxisId="score"
                      orientation="right"
                      stroke="#f59e0b"
                    />

                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#111c2e",
                        border: "1px solid #334155",
                        borderRadius: "8px",
                        color: "#ffffff",
                      }}
                      labelFormatter={(value) =>
                        `Observation ${value}`
                      }
                    />

                    <Legend />
                    {/* Highlight the actual incident observation */}
<ReferenceLine
  x={timeline.peak_observation_index}
  stroke="#ef4444"
  strokeWidth={2}
  strokeDasharray="5 5"
  label={{
    value: "INCIDENT",
    position: "insideTop",
    fill: "#ef4444",
    fontSize: 12,
    fontWeight: 700,
  }}
/>

{/* Red marker at the anomaly score */}
<ReferenceDot
  x={timeline.peak_observation_index}
  y={
    timeline.timeline.find(
      (point) =>
        point.observation_index ===
        timeline.peak_observation_index
    )?.anomaly_score ?? 0
  }
  yAxisId="score"
  r={8}
  fill="#ef4444"
  stroke="#ffffff"
  strokeWidth={2}
/>

                    <Line
                      yAxisId="feature"
                      type="monotone"
                      dataKey="feature_value"
                      name="Feature 0 value"
                      stroke="#38bdf8"
                      dot={false}
                      isAnimationActive={false}
                    />

                    <Line
                      yAxisId="score"
                      type="monotone"
                      dataKey="anomaly_score"
                      name="Anomaly score"
                      stroke="#f59e0b"
                      dot={false}
                      isAnimationActive={false}
                    />

                    <Line
                      yAxisId="score"
                      type="monotone"
                      dataKey="pot_threshold"
                      name="POT threshold"
                      stroke="#a78bfa"
                      strokeDasharray="5 5"
                      dot={false}
                      isAnimationActive={false}
                    />

                  </LineChart>

                </ResponsiveContainer>

              </div>

              <p style={{ color: "#94a3b8", fontSize: "12px" }}>
                Timeline window: {timeline.observations_returned} observations.
                Feature dimensions are anonymous in the SMD dataset.
              </p>

            </>
          )}

        </div>
      )}

      {/* Incident status management */}

      <div style={sectionStyle}>

        <h2>Incident Status Management</h2>

        <p style={{ color: "#94a3b8" }}>
          Update the incident lifecycle status.
        </p>

        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            gap: "12px",
            alignItems: "center",
            marginTop: "20px",
          }}
        >

          <select
            value={selectedStatus}
            onChange={(event) => {
              setSelectedStatus(
                event.target.value as IncidentStatus
              );

              setStatusError(null);
              setStatusMessage(null);
            }}
            disabled={updatingStatus}
            style={{
              background: "#0f172a",
              color: "#ffffff",
              border: "1px solid #334155",
              borderRadius: "8px",
              padding: "12px 16px",
              minWidth: "190px",
              fontSize: "15px",
            }}
          >

            <option value="open">Open</option>
            <option value="investigating">Investigating</option>
            <option value="resolved">Resolved</option>

          </select>

          <button
            onClick={handleStatusUpdate}
            disabled={updatingStatus}
            style={{
              background: updatingStatus ? "#475569" : "#0284c7",
              color: "#ffffff",
              border: "none",
              borderRadius: "8px",
              padding: "12px 20px",
              fontWeight: 600,
              cursor: updatingStatus ? "not-allowed" : "pointer",
            }}
          >
            {updatingStatus ? "Updating..." : "Update Status"}
          </button>

        </div>

        {selectedStatus === "resolved" && (
          <div style={{ marginTop: "20px" }}>

            <label
              htmlFor="resolution-notes"
              style={{
                display: "block",
                color: "#cbd5e1",
                marginBottom: "8px",
                fontWeight: 600,
              }}
            >
              Resolution Notes (required)
            </label>

            <textarea
              id="resolution-notes"
              value={resolutionNotes}
              onChange={(event) =>
                setResolutionNotes(event.target.value)
              }
              disabled={updatingStatus}
              placeholder="Describe what caused the incident and how it was resolved..."
              rows={4}
              maxLength={5000}
              style={{
                width: "100%",
                boxSizing: "border-box",
                background: "#0f172a",
                color: "#ffffff",
                border: "1px solid #334155",
                borderRadius: "8px",
                padding: "12px",
                fontSize: "14px",
                resize: "vertical",
              }}
            />

            <p style={{ color: "#94a3b8", fontSize: "12px" }}>
              {resolutionNotes.length}/5000 characters
            </p>

          </div>
        )}

        {incident.status === "resolved" && (
          <div
            style={{
              marginTop: "20px",
              padding: "16px",
              border: "1px solid #166534",
              borderRadius: "8px",
              background: "rgba(34, 197, 94, 0.08)",
            }}
          >

            <h3 style={{ color: "#4ade80", marginTop: 0 }}>
              Resolution Record
            </h3>

            <p
              style={{
                color: "#cbd5e1",
                whiteSpace: "pre-wrap",
              }}
            >
              {incident.resolution_notes ||
                "No resolution notes were recorded."}
            </p>

            {incident.resolved_at && (
              <p
                style={{
                  color: "#94a3b8",
                  marginBottom: 0,
                }}
              >
                Resolved at:{" "}
                {new Date(incident.resolved_at).toLocaleString()}
              </p>
            )}

          </div>
        )}

        {statusMessage && (
          <p style={{ color: "#22c55e", marginTop: "16px" }}>
            {statusMessage}
          </p>
        )}

        {statusError && (
          <p style={{ color: "#f87171", marginTop: "16px" }}>
            {statusError}
          </p>
        )}

      </div>

      {/* Incident status history */}

      <div style={sectionStyle}>

        <h2>Incident History</h2>

        <p style={{ color: "#94a3b8" }}>
          A chronological record of incident status changes.
        </p>

        {historyLoading && (
          <p style={{ color: "#94a3b8" }}>
            Loading incident history...
          </p>
        )}

        {!historyLoading && historyError && (
          <p style={{ color: "#f87171" }}>
            {historyError}
          </p>
        )}

        {!historyLoading &&
          !historyError &&
          statusHistory.length === 0 && (
            <p style={{ color: "#94a3b8" }}>
              No status changes have been recorded yet.
            </p>
          )}

        {!historyLoading &&
          !historyError &&
          statusHistory.length > 0 && (

            <div
              style={{
                marginTop: "24px",
                borderLeft: "2px solid #334155",
                paddingLeft: "22px",
                marginLeft: "8px",
              }}
            >

              {statusHistory.map((record, index) => (

                <div
                  key={record.id}
                  style={{
                    position: "relative",
                    marginBottom:
                      index === statusHistory.length - 1
                        ? "0"
                        : "26px",
                  }}
                >

                  <span
                    style={{
                      position: "absolute",
                      left: "-30px",
                      top: "4px",
                      width: "14px",
                      height: "14px",
                      borderRadius: "50%",
                      background: "#38bdf8",
                      border: "3px solid #111c2e",
                    }}
                  />

                  <div
                    style={{
                      background: "#0f172a",
                      border: "1px solid #263449",
                      borderRadius: "10px",
                      padding: "16px",
                    }}
                  >

                    <h3
                      style={{
                        marginTop: 0,
                        color: "#e2e8f0",
                      }}
                    >
                      {record.previous_status ?? "Created"}{" "}
                      <span style={{ color: "#38bdf8" }}>
                        →
                      </span>{" "}
                      {record.new_status}
                    </h3>

                    <p
                      style={{
                        color: "#94a3b8",
                        fontSize: "13px",
                      }}
                    >
                      {new Date(
                        record.changed_at
                      ).toLocaleString()}
                    </p>

                    {record.change_notes && (
                      <div
                        style={{
                          marginTop: "12px",
                          padding: "12px",
                          background: "#111c2e",
                          borderRadius: "8px",
                        }}
                      >

                        <strong style={{ color: "#cbd5e1" }}>
                          Notes
                        </strong>

                        <p
                          style={{
                            color: "#94a3b8",
                            whiteSpace: "pre-wrap",
                            marginBottom: 0,
                          }}
                        >
                          {record.change_notes}
                        </p>

                      </div>
                    )}

                  </div>

                </div>

              ))}

            </div>

          )}

      </div>

      {/* AI investigation overview */}

      <div className="incident-information-card">

        <h2>AI Investigation</h2>

        <p>
          This incident was detected by the Isolation Forest
          anomaly detection model.
        </p>

        <p>Detection source: {incidentType}</p>

        <p>
          Anomaly score: {incident.anomaly_score.toFixed(6)}
        </p>

        <p>
          A lower anomaly score represents a more unusual
          observation according to the trained model.
        </p>

      </div>

      {/* Investigation loading */}

      {investigationLoading && (
        <div style={sectionStyle}>
          <h2>Incident Investigation</h2>
          <p>Analysing incident features...</p>
        </div>
      )}

      {/* Investigation error */}

      {!investigationLoading && investigationError && (
        <div style={sectionStyle}>
          <h2>Investigation unavailable</h2>

          <p style={{ color: "#f87171" }}>
            {investigationError}
          </p>
        </div>
      )}

      {/* Investigation results */}

      {!investigationLoading && investigation && (
        <>

          <div style={sectionStyle}>

            <span
              style={{
                color: "#38bdf8",
                fontSize: "12px",
                fontWeight: 700,
                letterSpacing: "1px",
              }}
            >
              AI INVESTIGATION CENTER
            </span>

            <h2 style={{ marginTop: "10px" }}>
              Feature Investigation Report
            </h2>

            <p style={{ color: "#94a3b8" }}>
              Statistical analysis of incident measurements
              against the training baseline.
            </p>

            <p style={{ color: "#94a3b8" }}>
              Dataset: {incidentType}
            </p>

          </div>

          {/* Investigation summary */}

          <div
            style={{
              display: "grid",
              gridTemplateColumns:
                "repeat(auto-fit, minmax(180px, 1fr))",
              gap: "16px",
              marginTop: "20px",
            }}
          >

            <div style={cardStyle}>
              <p style={{ color: "#94a3b8" }}>
                Features Analysed
              </p>

              <h2 style={{ color: "#38bdf8" }}>
                {investigation.features_analysed}
              </h2>
            </div>

            <div style={cardStyle}>
              <p style={{ color: "#94a3b8" }}>
                Unusual Features
              </p>

              <h2 style={{ color: "#38bdf8" }}>
                {unusualFeatureCount}
              </h2>
            </div>

            <div style={cardStyle}>
              <p style={{ color: "#94a3b8" }}>
                Highest Absolute Z-score
              </p>

              <h2 style={{ color: "#f59e0b" }}>
                {highestDeviation
                  ? highestDeviation.absolute_deviation.toFixed(2) + "σ"
                  : "N/A"}
              </h2>
            </div>

            <div style={cardStyle}>
              <p style={{ color: "#94a3b8" }}>
                Incident Severity
              </p>

              <h2
                style={{
                  color:
                    severityColor[
                      investigation.severity.toLowerCase()
                    ] || "#ffffff",
                  textTransform: "capitalize",
                }}
              >
                {investigation.severity}
              </h2>
            </div>

          </div>

          {/* AI ROOT CAUSE ANALYSIS */}

          {isSystemMetrics && (
            <div style={sectionStyle}>

              <span
                style={{
                  color: "#38bdf8",
                  fontSize: "12px",
                  fontWeight: 700,
                  letterSpacing: "1px",
                }}
              >
                AI-POWERED ANALYSIS
              </span>

              <h2 style={{ marginTop: "10px" }}>
                AI Root Cause Analysis
              </h2>

              <p style={{ color: "#94a3b8" }}>
                Possible explanations generated from unusual system
                measurements and supporting statistical evidence.
              </p>

              {investigation.hypothesis_summary && (
                <div
                  style={{
                    background: "#0f172a",
                    border: "1px solid #334155",
                    borderRadius: "10px",
                    padding: "16px",
                    marginTop: "16px",
                  }}
                >

                  <p style={{ color: "#e2e8f0" }}>
                    {investigation.hypothesis_summary.message}
                  </p>

                  <p style={{ color: "#94a3b8" }}>
                    Total hypotheses:{" "}
                    {investigation.hypothesis_summary.total_hypotheses}
                  </p>

                  <p style={{ color: "#94a3b8" }}>
                    High confidence:{" "}
                    {investigation.hypothesis_summary.high_confidence_hypotheses ?? 0}
                  </p>

                  <p style={{ color: "#94a3b8" }}>
                    Moderate confidence:{" "}
                    {investigation.hypothesis_summary.moderate_confidence_hypotheses ?? 0}
                  </p>

                  <p style={{ color: "#fbbf24" }}>
                    Status: {investigation.hypothesis_summary.status}
                  </p>

                </div>
              )}

              {(!investigation.root_cause_hypotheses ||
                investigation.root_cause_hypotheses.length === 0) ? (

                <div
                  style={{
                    marginTop: "18px",
                    padding: "18px",
                    background: "#0f172a",
                    border: "1px dashed #475569",
                    borderRadius: "10px",
                  }}
                >

                  <h3 style={{ color: "#e2e8f0" }}>
                    No Root Cause Hypotheses Available
                  </h3>

                  <p style={{ color: "#94a3b8" }}>
                    There is insufficient evidence to generate a
                    possible root cause for this incident.
                  </p>

                </div>

              ) : (

                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns:
                      "repeat(auto-fit, minmax(280px, 1fr))",
                    gap: "16px",
                    marginTop: "20px",
                  }}
                >

                  {investigation.root_cause_hypotheses.map(
                    (hypothesis, index) => (

                      <div
                        key={`${hypothesis.hypothesis}-${index}`}
                        style={{
                          background: "#0f172a",
                          border: "1px solid #334155",
                          borderRadius: "10px",
                          padding: "18px",
                        }}
                      >

                        <div
                          style={{
                            display: "flex",
                            justifyContent: "space-between",
                            alignItems: "center",
                            gap: "10px",
                            flexWrap: "wrap",
                          }}
                        >

                          <h3 style={{ color: "#e2e8f0" }}>
                            Hypothesis {index + 1}
                          </h3>

                          <span
                            style={{
                              color:
                                hypothesis.confidence.toLowerCase() === "high"
                                  ? "#22c55e"
                                  : "#f59e0b",
                              fontWeight: 700,
                              fontSize: "13px",
                            }}
                          >
                            {hypothesis.confidence} Confidence
                          </span>

                        </div>

                        <h4 style={{ color: "#38bdf8" }}>
                          {hypothesis.hypothesis}
                        </h4>

                        <p style={{ color: "#cbd5e1", lineHeight: 1.6 }}>
                          {hypothesis.description}
                        </p>

                        <p style={{ color: "#94a3b8", fontSize: "13px" }}>
                          Evidence count: {hypothesis.evidence_count}
                        </p>

                        <h4 style={{ color: "#e2e8f0" }}>
                          Supporting Evidence
                        </h4>

                        {hypothesis.supporting_features.map(
                          (feature, featureIndex) => (

                            <div
                              key={`${feature.feature_name}-${featureIndex}`}
                              style={{
                                padding: "10px",
                                marginTop: "8px",
                                background: "#111c2e",
                                borderRadius: "8px",
                              }}
                            >

                              <strong style={{ color: "#38bdf8" }}>
                                {feature.feature_name}
                              </strong>

                              <p style={{ color: "#cbd5e1" }}>
                                Input value: {feature.feature_value.toFixed(3)}
                              </p>

                              <p style={{ color: "#f59e0b" }}>
                                Z-score: {feature.z_score.toFixed(3)}
                              </p>

                              <p style={{ color: "#f59e0b" }}>
                                Absolute deviation:{" "}
                                {feature.absolute_deviation.toFixed(3)}σ
                              </p>

                            </div>
                          )
                        )}

                        <div
                          style={{
                            marginTop: "14px",
                            padding: "12px",
                            background: "rgba(56, 189, 248, 0.07)",
                            borderRadius: "8px",
                          }}
                        >

                          <strong style={{ color: "#38bdf8" }}>
                            Confidence Basis
                          </strong>

                          <p style={{ color: "#cbd5e1" }}>
                            {hypothesis.confidence_basis}
                          </p>

                        </div>

                        <p
                          style={{
                            color: "#fbbf24",
                            fontSize: "13px",
                          }}
                        >
                          Status: {hypothesis.status}
                        </p>

                      </div>
                    )
                  )}

                </div>
              )}

              <div
                style={{
                  marginTop: "20px",
                  padding: "14px",
                  background: "rgba(180, 83, 9, 0.08)",
                  border: "1px solid #92400e",
                  borderRadius: "8px",
                }}
              >

                <strong style={{ color: "#fbbf24" }}>
                  Important Investigation Note
                </strong>

                <p style={{ color: "#cbd5e1" }}>
                  These hypotheses are possible explanations based on
                  statistical evidence. They are not confirmed root
                  causes and require further validation.
                </p>

              </div>

            </div>
          )}

          {/* Top unusual features chart */}

          <div style={sectionStyle}>

            <h2>Top Unusual Features</h2>

            <p style={{ color: "#94a3b8" }}>
              Features ranked by absolute standardised deviation.
            </p>

            <div style={{ width: "100%", height: 360 }}>

              <ResponsiveContainer width="100%" height="100%">

                <BarChart
                  data={chartData}
                  margin={{
                    top: 20,
                    right: 20,
                    left: 10,
                    bottom: 30,
                  }}
                >

                  <CartesianGrid
                    strokeDasharray="3 3"
                    stroke="#263449"
                    vertical={false}
                  />

                  <XAxis
                    dataKey="name"
                    stroke="#94a3b8"
                    tick={{
                      fill: "#94a3b8",
                      fontSize: 11,
                    }}
                    interval={0}
                    angle={-25}
                    textAnchor="end"
                    height={75}
                  />

                  <YAxis
                    stroke="#94a3b8"
                    tick={{ fill: "#94a3b8" }}
                    label={{
                      value: "Absolute Z-score",
                      angle: -90,
                      position: "insideLeft",
                      fill: "#94a3b8",
                    }}
                  />

                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#111c2e",
                      border: "1px solid #334155",
                      borderRadius: "8px",
                      color: "#ffffff",
                    }}
                    formatter={(value) => [
                      Number(value).toFixed(3) + "σ",
                      "Absolute deviation",
                    ]}
                  />

                  <Bar
                    dataKey="deviation"
                    name="Absolute deviation"
                    radius={[5, 5, 0, 0]}
                  >

                    {chartData.map((entry, index) => (

                      <Cell
                        key={entry.featureIndex}
                        fill={
                          index === 0
                            ? "#f59e0b"
                            : "#38bdf8"
                        }
                      />

                    ))}

                  </Bar>

                </BarChart>

              </ResponsiveContainer>

            </div>

          </div>

          {/* Feature investigation table */}

          <div style={sectionStyle}>

            <h2>Feature Investigation Details</h2>

            <p style={{ color: "#94a3b8" }}>
              {isSystemMetrics
                ? "System performance measurements compared with the training baseline."
                : "All 30 input features compared with the training baseline. Original SMD columns are included for traceability."}
            </p>

            <div
              style={{
                overflowX: "auto",
                marginTop: "20px",
              }}
            >

              <table
                style={{
                  width: "100%",
                  borderCollapse: "collapse",
                  minWidth: isSystemMetrics ? "900px" : "850px",
                  textAlign: "left",
                }}
              >

                <thead>

                  <tr style={{ color: "#94a3b8" }}>

                    <th style={{ padding: "14px" }}>
                      {isSystemMetrics
                        ? "System Metric"
                        : "Model Feature"}
                    </th>

                    {!isSystemMetrics && (
                      <th style={{ padding: "14px" }}>
                        Original SMD Column
                      </th>
                    )}

                    <th style={{ padding: "14px" }}>
                      Input Value
                    </th>

                    <th style={{ padding: "14px" }}>
                      Training Mean
                    </th>

                    <th style={{ padding: "14px" }}>
                      Training Std
                    </th>

                    <th style={{ padding: "14px" }}>
                      Z-score
                    </th>

                    <th style={{ padding: "14px" }}>
                      Absolute Deviation
                    </th>

                    {isSystemMetrics && (
                      <th style={{ padding: "14px" }}>
                        Indicator
                      </th>
                    )}

                  </tr>

                </thead>

                <tbody>

                  {investigation.all_features.map(
                    (feature, index) => (

                      <tr
                        key={feature.feature_index}
                        style={{
                          borderTop: "1px solid #263449",
                          background:
                            feature.indicator === "Unusual" ||
                            (!isSystemMetrics && index === 0)
                              ? "rgba(245, 158, 11, 0.08)"
                              : "transparent",
                        }}
                      >

                        <td style={{ padding: "14px" }}>
                          {feature.feature_name ||
                            `Feature ${feature.feature_index}`}
                        </td>

                        {!isSystemMetrics && (
                          <td style={{ padding: "14px" }}>
                            {feature.original_smd_column ?? "N/A"}
                          </td>
                        )}

                        <td style={{ padding: "14px" }}>
                          {feature.feature_value.toFixed(6)}
                        </td>

                        <td style={{ padding: "14px" }}>
                          {feature.training_mean.toFixed(6)}
                        </td>

                        <td style={{ padding: "14px" }}>
                          {feature.training_std.toFixed(6)}
                        </td>

                        <td style={{ padding: "14px" }}>
                          {feature.z_score.toFixed(3)}
                        </td>

                        <td
                          style={{
                            padding: "14px",
                            color:
                              feature.indicator === "Unusual" ||
                              (!isSystemMetrics && index === 0)
                                ? "#f59e0b"
                                : "#38bdf8",
                            fontWeight: 700,
                          }}
                        >
                          {feature.absolute_deviation.toFixed(3)}σ
                        </td>

                        {isSystemMetrics && (
                          <td
                            style={{
                              padding: "14px",
                              color:
                                feature.indicator === "Unusual"
                                  ? "#f59e0b"
                                  : "#22c55e",
                              fontWeight: 600,
                            }}
                          >
                            {feature.indicator ?? "N/A"}
                          </td>
                        )}

                      </tr>
                    )
                  )}

                </tbody>

              </table>

            </div>

          </div>

          {/* Investigation note */}

          <div
            style={{
              ...sectionStyle,
              borderColor: "#b45309",
              background: "rgba(180, 83, 9, 0.08)",
            }}
          >

            <h3 style={{ color: "#fbbf24" }}>
              Important Investigation Note
            </h3>

            <p style={{ color: "#cbd5e1" }}>
              {investigation.investigation_note}
            </p>

            {!isSystemMetrics && (
              <p style={{ color: "#cbd5e1" }}>
                The available SMD dataset does not provide
                semantic names for its individual feature
                dimensions. Therefore, these results identify
                unusual measurements but cannot independently
                establish a confirmed infrastructure root cause.
              </p>
            )}

          </div>

        </>
      )}

    </div>
  );
}

export default IncidentDetails;