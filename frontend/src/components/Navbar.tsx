
function Navbar() {
  return (
    <header className="navbar">
      <div>
        <h2>Dashboard Overview</h2>
        <p>Monitor your infrastructure and incidents</p>
      </div>

      <div className="navbar-right">
        <span className="system-status">
          <span className="status-dot"></span>
          All Systems Operational
        </span>

        <button className="notification-button" type="button">
          Notifications
        </button>

        <div className="user-profile">
          AS
        </div>
      </div>
    </header>
  )
}

export default Navbar
