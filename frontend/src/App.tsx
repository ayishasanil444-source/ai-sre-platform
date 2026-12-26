
import { useCallback, useEffect, useState } from "react";

import Sidebar from "./components/sidebar";
import Navbar from "./components/Navbar";
import MetricCard from "./components/MetricCard";
import IncidentChart from "./components/IncidentChart";
import IncidentTable from "./components/IncidentTable";

import IncidentDetails from "./pages/IncidentDetails";
import HistoricalInvestigations from "./pages/HistoricalInvestigations";

import {
  getIncidents,
  type Incident,
} from "./services/api";

import "./App.css";

type Page = "dashboard" | "historical";

function App() {

  // --------------------------------------------------
  // 1. Application states
  // --------------------------------------------------

  const [incidents, setIncidents] = useState<Incident[]>([]);

  const [loading, setLoading] = useState(true);

  const [error, setError] = useState<string | null>(null);

  // Selected incident database ID
  const [selectedIncidentId, setSelectedIncidentId] =
    useState<number | null>(null);

  // Current page
  const [currentPage, setCurrentPage] =
    useState<Page>("dashboard");


  // --------------------------------------------------
  // 2. Fetch incident records
  // --------------------------------------------------

  const refreshIncidents = useCallback(async () => {

    try {

      setError(null);

      const data = await getIncidents();

      setIncidents(data);

    } catch (err) {

      setError(
        err instanceof Error
          ? err.message
          : "Unable to load dashboard data"
      );

      throw err;
    }

  }, []);


  // --------------------------------------------------
  // 3. Load dashboard data
  // --------------------------------------------------

  useEffect(() => {

    async function loadDashboard() {

      try {

        await refreshIncidents();

      } catch {
        // Error is already stored in state
      } finally {

        setLoading(false);
      }
    }

    loadDashboard();

  }, [refreshIncidents]);


  // --------------------------------------------------
  // 4. Calculate dashboard metrics
  // --------------------------------------------------

  const totalIncidents = incidents.length;

  const criticalIncidents = incidents.filter(
    (incident) =>
      incident.severity.toLowerCase() === "critical"
  ).length;

  const investigatingIncidents = incidents.filter(
    (incident) =>
      incident.status.toLowerCase() === "investigating"
  ).length;

  const resolvedIncidents = incidents.filter(
    (incident) =>
      incident.status.toLowerCase() === "resolved"
  ).length;


  // --------------------------------------------------
  // 5. Navigation function
  // --------------------------------------------------

  function handleNavigation(page: Page) {

    setCurrentPage(page);

    setSelectedIncidentId(null);
  }


  // --------------------------------------------------
  // 6. Main application layout
  // --------------------------------------------------

  return (

    <div className="app-container">

      {/* Sidebar */}

      <Sidebar
        currentPage={currentPage}
        onNavigate={handleNavigation}
      />


      {/* Main content */}

      <main className="main-content">

        <Navbar />


        {/* ------------------------------------------ */}
        {/* Incident Details Page */}
        {/* ------------------------------------------ */}

        {selectedIncidentId !== null ? (

          <IncidentDetails
            incidentId={selectedIncidentId}
            onBack={() => setSelectedIncidentId(null)}
          />


        ) : currentPage === "historical" ? (


          /* ---------------------------------------- */
          /* Historical Investigations Page */
          /* ---------------------------------------- */

          <HistoricalInvestigations />


        ) : (


          /* ---------------------------------------- */
          /* Main Dashboard */
          /* ---------------------------------------- */

          <section className="dashboard-content">

            <h1>Welcome to AI SRE Platform</h1>

            <p>
              Intelligent Incident Detection and Resolution
            </p>


            {/* Dashboard loading state */}

            {loading ? (

              <p>Loading dashboard metrics...</p>


            ) : error ? (


              /* Error message */

              <div role="alert">

                <p>Error: {error}</p>

                <button
                  onClick={() => {

                    setLoading(true);

                    refreshIncidents()
                      .catch(() => {})
                      .finally(() => setLoading(false));

                  }}
                >
                  Retry
                </button>

              </div>


            ) : (


              /* Dashboard metric cards */

              <div className="metrics-grid">

                <MetricCard
                  title="Total Incidents"
                  value={totalIncidents}
                  description="All recorded incidents"
                  color="#38bdf8"
                />

                <MetricCard
                  title="Critical Incidents"
                  value={criticalIncidents}
                  description="Require urgent attention"
                  color="#ef4444"
                />

                <MetricCard
                  title="Investigating"
                  value={investigatingIncidents}
                  description="Currently under investigation"
                  color="#f59e0b"
                />

                <MetricCard
                  title="Resolved"
                  value={resolvedIncidents}
                  description="Successfully resolved"
                  color="#22c55e"
                />

              </div>

            )}


            {/* Incident chart */}

            <div className="dashboard-charts">

              <IncidentChart />

            </div>


            {/* Incident table */}

            <div className="dashboard-table">

              {!loading && !error && (

                <IncidentTable
                  incidents={incidents}
                  onStatusUpdated={refreshIncidents}
                  onSelectIncident={setSelectedIncidentId}
                />

              )}

            </div>

          </section>

        )}

      </main>

    </div>

  );
}

export default App;
