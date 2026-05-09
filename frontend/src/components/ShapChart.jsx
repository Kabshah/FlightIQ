import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts';

export default function ShapChart({ data }) {
  // We want to map SHAP values to absolute size for the bar length, 
  // but color them based on if they push toward delay or toward on-time.
  
  // Format data for recharts
  const chartData = data.map(item => ({
    name: item.feature.replace('_encoded', '').replace(/([A-Z])/g, ' $1').trim(), // Make legible
    value: item.impact,
    abs_value: Math.abs(item.impact)
  })).sort((a, b) => a.abs_value - b.abs_value); // Sort ascending so largest is at top

  const CustomTooltip = ({ active, payload }) => {
    if (active && payload && payload.length) {
      const data = payload[0].payload;
      return (
        <div className="bg-white border border-brand-border p-3 shadow-md rounded text-sm z-50">
          <p className="font-semibold mb-1">{data.name}</p>
          <p className={data.value >= 0 ? "text-brand-warning" : "text-brand-primary"}>
            Impact: {data.value.toFixed(4)}
          </p>
          <p className="text-xs text-brand-text-secondary mt-1">
            {data.value >= 0 ? "Increases" : "Decreases"} probability of delay
          </p>
        </div>
      );
    }
    return null;
  };

  if(!chartData || chartData.length === 0) {
     return <div className="flex h-full items-center justify-center text-sm text-brand-text-secondary">No factors available</div>
  }

  return (
    <ResponsiveContainer width="100%" height="100%">
      <BarChart
        layout="vertical"
        data={chartData}
        margin={{ top: 10, right: 20, left: 20, bottom: 0 }}
      >
        <XAxis type="number" fontSize={12} axisLine={false} tickLine={false} />
        <YAxis 
          dataKey="name" 
          type="category" 
          axisLine={false}
          tickLine={false}
          fontSize={12}
          width={100}
        />
        <Tooltip cursor={{fill: '#F8F7F4'}} content={<CustomTooltip />} />
        <Bar dataKey="value" radius={[0, 4, 4, 0]} maxBarSize={40}>
          {chartData.map((entry, index) => (
            <Cell 
              key={`cell-${index}`} 
              fill={entry.value >= 0 ? 'var(--color-brand-warning)' : 'var(--color-brand-primary)'} 
            />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
