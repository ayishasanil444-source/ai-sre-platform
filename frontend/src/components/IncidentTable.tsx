
import { useState } from 'react';

import {
  updateIncidentStatus,
  type Incident,
  type IncidentStatus,
} from '../services/api';

type IncidentTableProps = {
  incidents: Incident[];
  onStatusUpdated: () => Promise<void>;
  onSelectIncident: (incidentId: number) => void;
};

function IncidentTable({
  incidents,
  onStatusUpdated,
  onSelectIncident,
}: IncidentTableProps) {

  const [updatingId, setUpdatingId] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function handleStatusChange(
    incidentId: number,
    newStatus: IncidentStatus
  ) {
    try {
      setUpdatingId(incidentId);
      setError(null);

      await updateIncidentStatus(incidentId, newStatus);

      await onStatusUpdated();

    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Unable to update incident status'
      );
    } finally {
      setUpdatingId(null);
    }
  }

  return (
    <div className="incident-table-card">

      <div className="table-header">
        <div>
          <h2>Recent Incidents</h2>
          <p>Live incident records from PostgreSQL</p>
        </div>
      </div>

      {error && <p role="alert">{error}</p>}

      {incidents.length === 0 ? (
        <p>No incidents found.</p>
      ) : (

        <div className="table-wrapper">

          <table className="incident-table">

            <thead>
              <tr>
                <th>Incident ID</th>
                <th>Severity</th>
                <th>Anomaly Score</th>
                <th>Status</th>
                <th>Created At</th>
                <th>Update Status</th>
              </tr>
            </thead>

            <tbody>

              {incidents.map((incident) => (

                <tr key={incident.id}>

                  <td>
                    <button
                      className="incident-link"
                      onClick={() => onSelectIncident(incident.id)}
                    >
                      {incident.incident_id}
                    </button>
                  </td>

                  <td>
                    <span
                      className={`severity-badge ${incident.severity.toLowerCase()}`}
                    >
                      {incident.severity}
                    </span>
                  </td>

                  <td>
                    {incident.anomaly_score.toFixed(4)}
                  </td>

                  <td>
                    <span
                      className={`status-badge ${incident.status.toLowerCase()}`}
                    >
                      {incident.status}
                    </span>
                  </td>

                  <td>
                    {new Date(incident.created_at).toLocaleString()}
                  </td>

                  <td>
                    <select
                      value={incident.status}
                      disabled={updatingId === incident.id}
                      onChange={(event) =>
                        handleStatusChange(
                          incident.id,
                          event.target.value as IncidentStatus
                        )
                      }
                    >
                      <option value="open">Open</option>
                      <option value="investigating">Investigating</option>
                      <option value="resolved">Resolved</option>
                    </select>

                    {updatingId === incident.id && (
                      <span> Saving...</span>
                    )}
                  </td>

                </tr>

              ))}

            </tbody>

          </table>

        </div>
      )}

    </div>
  );
}

export default IncidentTable;
