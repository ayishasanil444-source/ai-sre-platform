type Page = "dashboard" | "historical" | "rca";

type SidebarProps = {
  currentPage: Page;
  onNavigate: (page: Page) => void;
};

function Sidebar({ currentPage, onNavigate }: SidebarProps) {
  return (
    <aside className="sidebar">
      <div className="sidebar-header">
        <h2>AI SRE</h2>
        <p>DevOps Platform</p>
      </div>

      <nav className="sidebar-nav">
        <button
          type="button"
          className={currentPage === "dashboard" ? "active" : ""}
          onClick={() => onNavigate("dashboard")}
        >
          Dashboard
        </button>

        <button
          type="button"
          className={currentPage === "dashboard" ? "" : ""}
          onClick={() => onNavigate("dashboard")}
        >
          Incidents
        </button>

        <button type="button" disabled>
          Monitoring
        </button>

        <button
          type="button"
          className={currentPage === "historical" ? "active" : ""}
          onClick={() => onNavigate("historical")}
        >
          Historical Investigations
        </button>

        <button
          type="button"
          className={currentPage === "rca" ? "active" : ""}
          onClick={() => onNavigate("rca")}
        >
          AI Root Cause Analysis
        </button>

        <button type="button" disabled>
          Runbooks
        </button>

        <button type="button" disabled>
          Settings
        </button>
      </nav>

      <div className="sidebar-footer">
        <p>AI SRE Platform</p>
        <span>Version 1.0</span>
      </div>
    </aside>
  );
}

export default Sidebar;