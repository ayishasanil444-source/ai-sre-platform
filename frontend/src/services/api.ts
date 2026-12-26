
const API_BASE_URL = "http://127.0.0.1:8000";

// Live incident data structure
export interface Incident {
  id: number;
  incident_id: string;
  anomaly_score: number;
  severity: string;
  status: string;
  resolution_notes?: string | null;
  resolved_at?: string | null;
  created_at: string;
}

// Allowed incident statuses
export type IncidentStatus =
  | "open"
  | "investigating"
  | "resolved";

// Historical investigation data structure
export interface HistoricalInvestigation {
  id: number;
  historical_incident_id: string;
  feature: number;
  training_mean: number;
  training_std: number;
  incident_mean: number;
  standardised_deviation: number;
  incident_start: number;
  incident_end: number;
  incident_duration: number;
}

// Incident status history record
export interface IncidentStatusHistoryRecord {
  id: number;
  previous_status: string | null;
  new_status: string;
  change_notes: string | null;
  changed_at: string;
}

// Complete incident history response
export interface IncidentStatusHistoryResponse {
  incident_id: string;
  incident_db_id: number;
  total_changes: number;
  history: IncidentStatusHistoryRecord[];
}

// Get all live incidents
export async function getIncidents(): Promise<Incident[]> {
  const response = await fetch(`${API_BASE_URL}/incidents`);

  if (!response.ok) {
    throw new Error("Failed to fetch incidents");
  }

  return await response.json();
}

// Update incident status and optional resolution notes
export async function updateIncidentStatus(
  incidentId: number,
  status: IncidentStatus,
  resolutionNotes?: string
): Promise<void> {
  const response = await fetch(
    `${API_BASE_URL}/incidents/${incidentId}/status`,
    {
      method: "PATCH",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        status,
        resolution_notes: resolutionNotes ?? null,
      }),
    }
  );

  if (!response.ok) {
    const errorData = await response.json().catch(() => null);

    throw new Error(
      errorData?.detail || "Failed to update incident status"
    );
  }
}

// Get details of one incident
export async function getIncidentById(
  incidentId: number
): Promise<Incident> {
  const response = await fetch(
    `${API_BASE_URL}/incidents/${incidentId}`
  );

  if (!response.ok) {
    throw new Error("Failed to fetch incident details");
  }

  return await response.json();
}

// Get historical investigation records
export async function getHistoricalInvestigations():
  Promise<HistoricalInvestigation[]> {

  const response = await fetch(
    `${API_BASE_URL}/historical-investigations`
  );

  if (!response.ok) {
    throw new Error(
      "Failed to fetch historical investigation records"
    );
  }

  return await response.json();
}

// Get status history for one incident
export async function getIncidentStatusHistory(
  incidentId: number
): Promise<IncidentStatusHistoryResponse> {

  const response = await fetch(
    `${API_BASE_URL}/incidents/${incidentId}/history`
  );

  if (!response.ok) {
    const errorData = await response.json().catch(() => null);

    throw new Error(
      errorData?.detail || "Failed to fetch incident status history"
    );
  }

  return await response.json();
}
