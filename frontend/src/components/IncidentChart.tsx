
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts'

const incidentData = [
  { time: '09:00', incidents: 4 },
  { time: '10:00', incidents: 7 },
  { time: '11:00', incidents: 5 },
  { time: '12:00', incidents: 12 },
  { time: '13:00', incidents: 8 },
  { time: '14:00', incidents: 15 },
  { time: '15:00', incidents: 9 },
  { time: '16:00', incidents: 6 },
]

function IncidentChart() {
  return (
    <div className="chart-card">
      <div className="chart-header">
        <div>
          <h3>Incident Trend</h3>
          <p>Incident activity over time</p>
        </div>

        <span className="chart-period">Today</span>
      </div>

      <div className="chart-container">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart
            data={incidentData}
            margin={{ top: 10, right: 20, left: 0, bottom: 5 }}
          >
            <CartesianGrid
              stroke="#263449"
              strokeDasharray="4 4"
              vertical={false}
            />

            <XAxis
              dataKey="time"
              stroke="#64748b"
              tick={{ fill: '#94a3b8', fontSize: 12 }}
              axisLine={false}
              tickLine={false}
            />

            <YAxis
              stroke="#64748b"
              tick={{ fill: '#94a3b8', fontSize: 12 }}
              axisLine={false}
              tickLine={false}
            />

            <Tooltip
              contentStyle={{
                backgroundColor: '#172235',
                border: '1px solid #334155',
                borderRadius: '8px',
                color: '#ffffff',
              }}
            />

            <Line
              type="monotone"
              dataKey="incidents"
              stroke="#38bdf8"
              strokeWidth={3}
              dot={{ fill: '#38bdf8', r: 4 }}
              activeDot={{ r: 7 }}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}

export default IncidentChart
