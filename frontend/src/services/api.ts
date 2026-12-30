
const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

// --------------------------------------------------
// INCIDENT TYPES
// --------------------------------------------------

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

export type IncidentStatus =
  | "open"
  | "investigating"
  | "resolved";

// --------------------------------------------------
// HISTORICAL INVESTIGATION TYPES
// --------------------------------------------------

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

// --------------------------------------------------
// INCIDENT STATUS HISTORY
// --------------------------------------------------

export interface IncidentStatusHistoryRecord {
  id: number;
  previous_status: string | null;
  new_status: string;
  change_notes: string | null;
  changed_at: string;
}

export interface IncidentStatusHistoryResponse {
  incident_id: string;
  incident_db_id: number;
  total_changes: number;
  history: IncidentStatusHistoryRecord[];
}

// --------------------------------------------------
// SMD FEATURE INVESTIGATION
// --------------------------------------------------

export interface InvestigationFeature {
  feature_index: number;
  original_smd_column: number;
  smd_dimension: number;
  feature_value: number;
  training_mean: number;
  training_std: number;
  z_score: number;
  absolute_deviation: number;
  std_safeguarded: boolean;
}

export interface InvestigationResponse {
  incident_id: string;
  incident_db_id: number;
  severity: string;
  anomaly_score: number;
  features_analysed: number;
  training_baseline_source: string;
  top_10_unusual_features: InvestigationFeature[];
  all_features: InvestigationFeature[];
  safeguarded_features: number[];
  numerical_safeguard: {
    minimum_standard_deviation: number;
    description: string;
  };
  rag_context: {
    status: string;
    query: string;
    similar_incidents: unknown[];
    recommended_runbooks: unknown[];
    retrieval_errors: {
      source: string;
      message: string;
    }[];
  };
  investigation_note: string;
}

// --------------------------------------------------
// AI RCA TYPES
// --------------------------------------------------

export interface RCAHypothesis {
  hypothesis: string;
  confidence: "low" | "medium" | "high";
  supporting_evidence: string[];
  contradicting_or_missing_evidence: string[];
  validation_steps: string[];
}

export interface RCARecommendedAction {
  priority: "P1" | "P2" | "P3";
  action: string;
  reason: string;
  risk: "low" | "medium" | "high";
}

export interface RCAAnalysis {
  executive_summary: string;
  incident_assessment: string;
  root_cause_hypotheses: RCAHypothesis[];
  recommended_actions: RCARecommendedAction[];
  additional_data_needed: string[];
  limitations: string[];
}

export interface RCAResponse {
  status: string;
  incident_id: string;
  model: string;
  analysis: RCAAnalysis;
  safety_note: string;
}

// --------------------------------------------------
// LANGGRAPH INVESTIGATION TYPES
// --------------------------------------------------

export interface LangGraphInvestigationResponse {
  status: string;
  workflow: string;
  incident_id: string | null;
  incident_db_id: number;
  completed_steps: string[];
  evidence: Record<string, unknown>;
  rag_context: Record<string, unknown>;
  rca: Record<string, unknown>;
  safety_note: string;
}

// --------------------------------------------------
// COMMON API ERROR HANDLER
// --------------------------------------------------

async function handleApiError(
  response: Response,
  fallbackMessage: string
): Promise<never> {
  const errorData = await response.json().catch(() => null);

  throw new Error(
    errorData?.detail || fallbackMessage
  );
}

// --------------------------------------------------
// GET ALL INCIDENTS
// --------------------------------------------------

export async function getIncidents(): Promise<Incident[]> {
  const response = await fetch(`${API_BASE_URL}/incidents`);

  if (!response.ok) {
    await handleApiError(response, "Failed to fetch incidents");
  }

  return response.json();
}

// --------------------------------------------------
// UPDATE INCIDENT STATUS
// --------------------------------------------------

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
    await handleApiError(
      response,
      "Failed to update incident status"
    );
  }
}

// --------------------------------------------------
// GET ONE INCIDENT
// --------------------------------------------------

export async function getIncidentById(
  incidentId: number
): Promise<Incident> {
  const response = await fetch(
    `${API_BASE_URL}/incidents/${incidentId}`
  );

  if (!response.ok) {
    await handleApiError(
      response,
      "Failed to fetch incident details"
    );
  }

  return response.json();
}

// --------------------------------------------------
// GET HISTORICAL INVESTIGATIONS
// --------------------------------------------------

export async function getHistoricalInvestigations():
  Promise<HistoricalInvestigation[]> {
  const response = await fetch(
    `${API_BASE_URL}/historical-investigations`
  );

  if (!response.ok) {
    await handleApiError(
      response,
      "Failed to fetch historical investigation records"
    );
  }

  return response.json();
}

// --------------------------------------------------
// GET INCIDENT STATUS HISTORY
// --------------------------------------------------

export async function getIncidentStatusHistory(
  incidentId: number
): Promise<IncidentStatusHistoryResponse> {
  const response = await fetch(
    `${API_BASE_URL}/incidents/${incidentId}/history`
  );

  if (!response.ok) {
    await handleApiError(
      response,
      "Failed to fetch incident status history"
    );
  }

  return response.json();
}

// --------------------------------------------------
// GET SMD STATISTICAL INVESTIGATION
// --------------------------------------------------

export async function getIncidentInvestigation(
  incidentId: number
): Promise<InvestigationResponse> {
  const response = await fetch(
    `${API_BASE_URL}/incidents/${incidentId}/investigation`
  );

  if (!response.ok) {
    await handleApiError(
      response,
      "Failed to fetch statistical investigation"
    );
  }

  return response.json();
}

// --------------------------------------------------
// GENERATE LLM ROOT CAUSE ANALYSIS
// --------------------------------------------------

export async function generateIncidentRCA(
  incidentId: number
): Promise<RCAResponse> {
  const response = await fetch(
    `${API_BASE_URL}/incidents/${incidentId}/rca`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
    }
  );

  if (!response.ok) {
    await handleApiError(
      response,
      "Failed to generate AI root cause analysis"
    );
  }

  return response.json();
}

// --------------------------------------------------
// RUN LANGGRAPH INVESTIGATION
// --------------------------------------------------

export async function runLangGraphInvestigation(
  incidentId: number
): Promise<LangGraphInvestigationResponse> {
  const response = await fetch(
    `${API_BASE_URL}/incidents/${incidentId}/investigation-graph`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
    }
  );

  if (!response.ok) {
    await handleApiError(
      response,
      "Failed to run LangGraph investigation"
    );
  }

  return response.json();
}
