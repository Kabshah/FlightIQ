export default function MetricCard({ label, value }) {
  return (
    <div className="rounded-lg border border-brand-border bg-white p-4 shadow-sm">
      <p className="text-sm font-medium text-brand-text-secondary mb-1">{label}</p>
      <p className="text-2xl font-semibold tracking-tight text-brand-primary tabular-nums">
        {value}
      </p>
    </div>
  );
}
