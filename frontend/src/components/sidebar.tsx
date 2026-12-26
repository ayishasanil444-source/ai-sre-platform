
type SidebarProps = {
  currentPage: "dashboard" | "historical";
  onNavigate: (page: "dashboard" | "historical") => void;
};

function Sidebar({
  currentPage,
  onNavigate,
}: SidebarProps) {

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
          onClick={() => onNavigate("dashboard")}
        >
          Incidents
        </button>

        <button type="button" className="disabled-nav">
          Monitoring
        </button>

        <button
          type="button"
          className={currentPage === "historical" ? "active" : ""}
          onClick={() => onNavigate("historical")}
        >
          Historical Investigations
        </button>

        <button type="button" className="disabled-nav">
          Runbooks
        </button>

        <button type="button" className="disabled-nav">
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
