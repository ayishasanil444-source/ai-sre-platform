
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
} from "recharts";

type IncidentDetailsProps = {
  incidentId: number;
  onBack: () => void;
};

type InvestigationFeature = {
  feature_index: number;
  original_smd_column: number;
  feature_value: number;
  training_mean: number;
  training_std: number;
  z_score: number;
  absolute_deviation: number;
  std_safeguarded: boolean;
};

type InvestigationResponse = {
  incident_id: string;
  incident_db_id: number;
  severity: string;
  anomaly_score: number;
  features_analysed: number;
  top_10_unusual_features: InvestigationFeature[];
  all_features: InvestigationFeature[];
  investigation_note: string;
};

const API_BASE_URL = "http://127.0.0.1:8000";

function IncidentDetails({
  incidentId,
  onBack,
}: IncidentDetailsProps) {
  const [incident, setIncident] = useState<Incident | null>(null);
  const [investigation, setInvestigation] =
    useState<InvestigationResponse | null>(null);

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

  // Fetch incident information
  useEffect(() => {
    let cancelled = false;

    async function fetchIncident() {
      try {
        setLoading(true);
        setError(null);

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

  // Fetch live investigation report
  useEffect(() => {
    let cancelled = false;

    async function fetchInvestigation() {
      try {
        setInvestigationLoading(true);
        setInvestigationError(null);

        const response = await fetch(
          `${API_BASE_URL}/incidents/${incidentId}/investigation`
        );

        if (!response.ok) {
          const errorData = await response.json();
          throw new Error(
            errorData.detail || "Unable to load investigation"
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
  }, [incidentId]);

  // Fetch incident status history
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

  // Update incident status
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

      const updatedHistory = await getIncidentStatusHistory(incidentId);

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

  // Loading and error states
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

  // Severity colours
  const severityColor: Record<string, string> = {
    critical: "#ef4444",
    high: "#f97316",
    medium: "#f59e0b",
    low: "#22c55e",
  };

  // Chart data
  const chartData =
    investigation?.top_10_unusual_features.map((feature) => ({
      name: `Feature ${feature.feature_index}`,
      deviation: feature.absolute_deviation,
      featureIndex: feature.feature_index,
    })) || [];

  const highestDeviation = investigation?.all_features[0];

  // Page design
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

  return (
    <div className="incident-details-page">
      <button className="back-button" onClick={onBack}>
        ← Back to Dashboard
      </button>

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
              setSelectedStatus(event.target.value as IncidentStatus);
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

        {/* Resolution notes input */}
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

        {/* Saved resolution record */}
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
          <p
            style={{
              color: "#22c55e",
              marginTop: "16px",
            }}
          >
            {statusMessage}
          </p>
        )}

        {statusError && (
          <p
            style={{
              color: "#f87171",
              marginTop: "16px",
            }}
          >
            {statusError}
          </p>
        )}
      </div>

      {/* Incident status history timeline */}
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

      {/* AI investigation */}
      <div className="incident-information-card">
        <h2>AI Investigation</h2>

        <p>
          This incident was detected by the Isolation Forest
          anomaly detection model.
        </p>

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
          </div>

          {/* Investigation summary cards */}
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
                Unusual Features Displayed
              </p>

              <h2 style={{ color: "#38bdf8" }}>
                {investigation.top_10_unusual_features.length}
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

          {/* Top unusual features chart */}
          <div style={sectionStyle}>
            <h2>Top 10 Unusual Features</h2>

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
                    tick={{ fill: "#94a3b8", fontSize: 12 }}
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
              All 30 input features compared with the
              training baseline. Original SMD columns are
              included for traceability.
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
                  minWidth: "850px",
                  textAlign: "left",
                }}
              >
                <thead>
                  <tr style={{ color: "#94a3b8" }}>
                    <th style={{ padding: "14px" }}>
                      Model Feature
                    </th>

                    <th style={{ padding: "14px" }}>
                      Original SMD Column
                    </th>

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
                            index === 0
                              ? "rgba(245, 158, 11, 0.08)"
                              : "transparent",
                        }}
                      >
                        <td style={{ padding: "14px" }}>
                          Feature {feature.feature_index}
                        </td>

                        <td style={{ padding: "14px" }}>
                          {feature.original_smd_column}
                        </td>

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
                              index === 0
                                ? "#f59e0b"
                                : "#38bdf8",
                            fontWeight: 700,
                          }}
                        >
                          {feature.absolute_deviation.toFixed(3)}σ
                        </td>
                      </tr>
                    )
                  )}
                </tbody>
              </table>
            </div>
          </div>

          {/* Interpretation notice */}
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

            <p style={{ color: "#cbd5e1" }}>
              The available SMD dataset does not provide
              semantic names for its individual feature
              dimensions. Therefore, these results identify
              unusual measurements but cannot independently
              establish a confirmed infrastructure root cause.
            </p>
          </div>
        </>
      )}
    </div>
  );
}

export default IncidentDetails;
