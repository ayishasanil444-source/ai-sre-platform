
type MetricCardProps = {
  title: string
  value: number
  description: string
  color: string
}

function MetricCard({
  title,
  value,
  description,
  color,
}: MetricCardProps) {
  return (
    <div className="metric-card">
      <p className="metric-title">{title}</p>

      <h2 style={{ color: color }}>{value}</h2>

      <p className="metric-description">{description}</p>
    </div>
  )
}

export default MetricCard
