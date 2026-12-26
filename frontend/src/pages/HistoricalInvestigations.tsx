
import { useEffect, useState } from "react";

import {
  BarChart,
  Bar,
  Cell,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from "recharts";

import {
  getHistoricalInvestigations,
  type HistoricalInvestigation,
} from "../services/api";

import "./HistoricalInvestigations.css";

function HistoricalInvestigations() {

  const [records, setRecords] = useState<
    HistoricalInvestigation[]
  >([]);

  const [loading, setLoading] = useState(true);

  const [error, setError] = useState<string | null>(null);

  // Fetch historical investigation records
  useEffect(() => {

    async function loadInvestigation() {

      try {

        setLoading(true);
        setError(null);

        const data = await getHistoricalInvestigations();

        setRecords(data);

      } catch (err) {

        setError(
          err instanceof Error
            ? err.message
            : "Unable to load historical investigation"
        );

      } finally {

        setLoading(false);
      }
    }

    loadInvestigation();

  }, []);

  // Loading state
  if (loading) {
    return (
      <section className="historical-page">
        <p className="historical-message">
          Loading historical investigation...
        </p>
      </section>
    );
  }

  // Error state
  if (error) {
    return (
      <section className="historical-page">
        <div className="historical-error">
          <h2>Unable to load investigation</h2>
          <p>{error}</p>
          <button onClick={() => window.location.reload()}>
            Retry
          </button>
        </div>
      </section>
    );
  }

  // Empty state
  if (records.length === 0) {
    return (
      <section className="historical-page">
        <h1>Historical Investigations</h1>
        <p>No historical investigation records found.</p>
      </section>
    );
  }

  // Summary calculations
  const firstRecord = records[0];

  const highestRecord = records.reduce(
    (highest, current) =>
      current.standardised_deviation >
      highest.standardised_deviation
        ? current
        : highest,
    records[0]
  );

  const averageDeviation =
    records.reduce(
      (total, record) =>
        total + record.standardised_deviation,
      0
    ) / records.length;

  // Feature deviation chart data
  const deviationChartData = records.map((record) => ({
    feature: `Feature ${record.feature}`,
    deviation: Number(
      record.standardised_deviation.toFixed(2)
    ),
    featureNumber: record.feature,
  }));

  // Training mean vs incident mean chart data
  const comparisonChartData = records.map((record) => ({
    feature: `Feature ${record.feature}`,
    trainingMean: Number(record.training_mean.toFixed(6)),
    incidentMean: Number(record.incident_mean.toFixed(6)),
  }));

  return (
    <section className="historical-page">

      {/* Page heading */}

      <div className="historical-header">

        <div>
          <span className="historical-eyebrow">
            AI INVESTIGATION CENTER
          </span>

          <h1>Historical Investigations</h1>

          <p>
            Explore historical anomaly patterns and
            feature-level statistical deviations.
          </p>
        </div>

        <span className="historical-id">
          {firstRecord.historical_incident_id}
        </span>

      </div>


      {/* Summary cards */}

      <div className="historical-summary-grid">

        <div className="historical-card">
          <span>Historical Incident</span>
          <h2>{firstRecord.historical_incident_id}</h2>
          <p>Investigation reference</p>
        </div>

        <div className="historical-card">
          <span>Incident Duration</span>
          <h2>{firstRecord.incident_duration} min</h2>
          <p>Historical event duration</p>
        </div>

        <div className="historical-card">
          <span>Investigated Features</span>
          <h2>{records.length}</h2>
          <p>Features with unusual deviations</p>
        </div>

        <div className="historical-card highest-card">
          <span>Highest Deviation</span>
          <h2>
            {highestRecord.standardised_deviation.toFixed(2)}σ
          </h2>
          <p>Feature {highestRecord.feature}</p>
        </div>

      </div>


      {/* Investigation overview */}

      <div className="historical-section">

        <div className="section-heading">
          <div>
            <h2>Investigation Overview</h2>
            <p>Historical event information</p>
          </div>
        </div>

        <div className="investigation-info-grid">

          <div>
            <span>Incident ID</span>
            <strong>
              {firstRecord.historical_incident_id}
            </strong>
          </div>

          <div>
            <span>Incident Start</span>
            <strong>{firstRecord.incident_start}</strong>
          </div>

          <div>
            <span>Incident End</span>
            <strong>{firstRecord.incident_end}</strong>
          </div>

          <div>
            <span>Average Deviation</span>
            <strong>{averageDeviation.toFixed(2)}σ</strong>
          </div>

        </div>

      </div>


      {/* Feature deviation analysis */}

      <div className="historical-section">

        <div className="section-heading">
          <div>
            <h2>Feature Deviation Analysis</h2>
            <p>
              Standardised deviation from training behaviour.
              Higher values indicate greater deviation.
            </p>
          </div>

          <span className="record-count">
            {records.length} features
          </span>
        </div>

        <div className="historical-chart">

          <ResponsiveContainer width="100%" height="100%">

            <BarChart
              data={deviationChartData}
              margin={{
                top: 20,
                right: 20,
                left: 10,
                bottom: 45,
              }}
            >

              <CartesianGrid
                strokeDasharray="3 3"
                stroke="#263449"
                vertical={false}
              />

              <XAxis
                dataKey="feature"
                stroke="#94a3b8"
                tick={{ fill: "#94a3b8", fontSize: 12 }}
                angle={-35}
                textAnchor="end"
                interval={0}
              />

              <YAxis
                stroke="#94a3b8"
                tick={{ fill: "#94a3b8" }}
                domain={[
                  0,
                  (dataMax: number) => Math.ceil(dataMax + 1),
                ]}
                label={{
                  value: "Standardised Deviation (σ)",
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
                  `${value}σ`,
                  "Deviation",
                ]}
              />

              <Bar
                dataKey="deviation"
                name="Deviation"
                radius={[5, 5, 0, 0]}
                maxBarSize={48}
              >

                {deviationChartData.map((entry) => (
                  <Cell
                    key={entry.featureNumber}
                    fill={
                      entry.featureNumber === highestRecord.feature
                        ? "#f59e0b"
                        : "#38bdf8"
                    }
                  />
                ))}

              </Bar>

            </BarChart>

          </ResponsiveContainer>

        </div>

        <div className="chart-legend-note">
          <span className="legend-dot highest-dot"></span>
          <span>Highest deviation: Feature {highestRecord.feature}</span>
          <span className="legend-dot normal-dot"></span>
          <span>Other investigated features</span>
        </div>

      </div>


      {/* Training vs incident comparison */}

      <div className="historical-section">

        <div className="section-heading">
          <div>
            <h2>Training vs Incident Comparison</h2>
            <p>
              Compare average feature values during training
              and the historical incident.
            </p>
          </div>
        </div>

        <div className="historical-chart">

          <ResponsiveContainer width="100%" height="100%">

            <BarChart
              data={comparisonChartData}
              margin={{
                top: 20,
                right: 20,
                left: 10,
                bottom: 45,
              }}
            >

              <CartesianGrid
                strokeDasharray="3 3"
                stroke="#263449"
                vertical={false}
              />

              <XAxis
                dataKey="feature"
                stroke="#94a3b8"
                tick={{ fill: "#94a3b8", fontSize: 12 }}
                angle={-35}
                textAnchor="end"
                interval={0}
              />

              <YAxis
                stroke="#94a3b8"
                tick={{ fill: "#94a3b8" }}
              />

              <Tooltip
                contentStyle={{
                  backgroundColor: "#111c2e",
                  border: "1px solid #334155",
                  borderRadius: "8px",
                  color: "#ffffff",
                }}
                formatter={(value) => [
                  Number(value).toFixed(6),
                ]}
              />

              <Legend />

              <Bar
                dataKey="trainingMean"
                name="Training Mean"
                fill="#64748b"
                radius={[4, 4, 0, 0]}
              />

              <Bar
                dataKey="incidentMean"
                name="Incident Mean"
                fill="#38bdf8"
                radius={[4, 4, 0, 0]}
              />

            </BarChart>

          </ResponsiveContainer>

        </div>

      </div>


      {/* Feature investigation table */}

      <div className="historical-section">

        <div className="section-heading">

          <div>
            <h2>Feature Investigation Details</h2>
            <p>
              Comparison between training and incident behaviour.
            </p>
          </div>

          <span className="record-count">
            {records.length} records
          </span>

        </div>

        <div className="historical-table-wrapper">

          <table className="historical-table">

            <thead>
              <tr>
                <th>Feature</th>
                <th>Training Mean</th>
                <th>Training Std</th>
                <th>Incident Mean</th>
                <th>Deviation</th>
              </tr>
            </thead>

            <tbody>

              {records.map((record) => (

                <tr
                  key={record.id}
                  className={
                    record.feature === highestRecord.feature
                      ? "highest-feature-row"
                      : ""
                  }
                >

                  <td>
                    <strong>Feature {record.feature}</strong>

                    {record.feature === highestRecord.feature && (
                      <span className="highest-label">
                        Highest
                      </span>
                    )}
                  </td>

                  <td>
                    {record.training_mean.toFixed(6)}
                  </td>

                  <td>
                    {record.training_std.toFixed(6)}
                  </td>

                  <td>
                    {record.incident_mean.toFixed(6)}
                  </td>

                  <td>
                    <span
                      className={
                        record.feature === highestRecord.feature
                          ? "deviation-value highest-deviation"
                          : "deviation-value"
                      }
                    >
                      {record.standardised_deviation.toFixed(2)}σ
                    </span>
                  </td>

                </tr>

              ))}

            </tbody>

          </table>

        </div>

      </div>


      {/* Interpretation notice */}

      <div className="investigation-notice">

        <h3>Important Investigation Note</h3>

        <p>
          These results identify features whose values
          deviated from their historical training behaviour.
          The feature numbers do not have known semantic
          meanings in the available dataset.
        </p>

        <p>
          Statistical deviation alone does not establish
          a confirmed root cause. Further investigation
          using system logs, metrics and operational context
          is required.
        </p>

      </div>

    </section>
  );
}

export default HistoricalInvestigations;
