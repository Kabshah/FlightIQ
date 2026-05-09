export default function ResultCard({ data }) {
  const prob = (data.delay_probability * 100).toFixed(1);
  const minutes = data.estimated_delay_minutes;
  
  // Logic for severity
  let badgeClass = "bg-[#D1FAE5] text-[#2D6A4F]";
  let badgeText = "On Time";
  
  if (data.delay_probability >= 0.5) {
    if (minutes > 45) {
      badgeClass = "bg-[#FEE2E2] text-[var(--color-brand-danger)]";
      badgeText = "Significant Delay";
    } else {
      badgeClass = "bg-[#FEF3C7] text-[#92400E]";
      badgeText = "Minor Delay";
    }
  }

  return (
    <div className="rounded-lg border border-brand-border bg-white p-6 shadow-sm flex flex-col justify-between h-full">
      <div>
        <div className="flex justify-between items-start mb-6">
          <h2 className="text-lg font-semibold text-brand-primary">Delay Probability</h2>
          <span className={`text-xs font-medium px-2.5 py-1 rounded ${badgeClass}`}>
            {badgeText}
          </span>
        </div>
        
        <div className="flex items-baseline gap-2 mb-2">
          <span className="text-5xl font-bold tracking-tight text-brand-primarytabular-nums font-mono">
            {prob}%
          </span>
          <span className="text-sm text-brand-text-secondary font-medium">chance of &gt;15 min delay</span>
        </div>

        <div className="w-full bg-brand-bg rounded-md h-2.5 mb-8 overflow-hidden">
          <div 
            className="bg-brand-primary h-2.5 rounded-md transition-all duration-1000" 
            style={{ width: `${prob}%` }}
          ></div>
        </div>
      </div>

      <div className="pt-6 border-t border-brand-border mt-auto">
        <h3 className="text-sm font-medium text-brand-text-secondary mb-1">Estimated Arrival Impact</h3>
        <p className="text-2xl font-semibold tabular-nums">
          {minutes > 0 ? `+${minutes.toFixed(0)} min` : `${Math.abs(minutes).toFixed(0)} min early`}
        </p>
      </div>
    </div>
  );
}
