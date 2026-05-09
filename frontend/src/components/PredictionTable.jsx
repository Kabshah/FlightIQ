export default function PredictionTable({ data }) {
  if (!data || data.length === 0) {
    return (
      <div className="text-sm text-brand-text-secondary py-4 w-full text-center border border-dashed border-brand-border mx-auto rounded-md">
        No recent predictions.
      </div>
    );
  }

  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-sm whitespace-nowrap">
        <thead className="border-b border-brand-border text-brand-text-secondary">
          <tr>
            <th className="pb-3 font-medium px-2">Time</th>
            <th className="pb-3 font-medium px-2">Route</th>
            <th className="pb-3 font-medium px-2">Dep. Delay</th>
            <th className="pb-3 font-medium px-2">Prediction</th>
            <th className="pb-3 font-medium px-2">Est. Arrival</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-brand-border">
          {data.map((row, idx) => {
            const isDelayed = row.prediction === 'Delayed';
            
            return (
              <tr key={idx} className="hover:bg-brand-bg transition-colors">
                <td className="py-3 px-2 text-brand-text-secondary">
                  {new Date(row.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                </td>
                <td className="py-3 px-2 font-mono text-brand-primary">
                  {row.airline} {row.origin}-{row.dest}
                </td>
                <td className="py-3 px-2 tabular-nums">
                  {row.dep_delay > 0 ? `+${row.dep_delay}` : row.dep_delay} min
                </td>
                <td className="py-3 px-2">
                  <span className={`px-2 py-0.5 rounded text-xs font-medium ${
                    isDelayed 
                      ? 'bg-[#FEF3C7] text-[#92400E]' 
                      : 'bg-[#D1FAE5] text-[#2D6A4F]'
                  }`}>
                    {row.prediction} ({(row.delay_probability * 100).toFixed(0)}%)
                  </span>
                </td>
                <td className="py-3 px-2 tabular-nums font-medium">
                  {row.estimated_delay_minutes > 0 ? `+${row.estimated_delay_minutes.toFixed(0)}` : row.estimated_delay_minutes.toFixed(0)} min
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
