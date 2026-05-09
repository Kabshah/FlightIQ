import { useEffect, useState } from 'react';
import { getMetrics, getHistory } from '../api/client';
import MetricCard from '../components/MetricCard';
import PredictionTable from '../components/PredictionTable';
import ShapChart from '../components/ShapChart';

export default function Dashboard() {
  const [metrics, setMetrics] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    const fetchData = async () => {
      try {
        const [metricsData, historyData] = await Promise.all([
          getMetrics(),
          getHistory()
        ]);
        setMetrics(metricsData);
        setHistory(historyData);
      } catch (err) {
        setError(err.message || 'Failed to load dashboard data');
      } finally {
        setLoading(false);
      }
    };
    fetchData();
  }, []);

  if (loading) {
    return (
      <div className="flex flex-col items-center justify-center py-20 min-h-[50vh]">
        <svg className="animate-spin h-8 w-8 text-brand-primary mb-4" viewBox="0 0 24 24">
          <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none"></circle>
          <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
        </svg>
        <p className="text-brand-text-secondary">Loading metrics...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="max-w-2xl mx-auto mt-10 p-6 bg-white border border-brand-border rounded-lg shadow-sm text-center">
        <h2 className="text-xl font-semibold text-brand-danger mb-2">Dashboard Error</h2>
        <p className="text-brand-text-secondary">{error}</p>
      </div>
    );
  }

  if (!metrics) return null;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Model Insights</h1>
        <p className="text-sm text-brand-text-secondary mt-1">
          Performance metrics for {metrics.classifier_name} &amp; {metrics.regressor_name}
        </p>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <MetricCard label="ROC-AUC" value={metrics.roc_auc.toFixed(4)} />
        <MetricCard label="F1 Score" value={metrics.f1_score.toFixed(4)} />
        <MetricCard label="Accuracy" value={`${(metrics.accuracy * 100).toFixed(1)}%`} />
        <MetricCard label="MAE (min)" value={metrics.mae.toFixed(1)} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-1 rounded-lg border border-brand-border bg-white p-6 shadow-sm min-h-[350px] flex flex-col">
          <h2 className="text-lg font-semibold mb-4 text-brand-primary">Global Feature Importance (SHAP)</h2>
          <div className="flex-1">
             {/* Map feature_importance structure {feature, importance} to {feature, impact} for ShapChart component which expects 'impact' */}
             <ShapChart data={metrics.feature_importance.map(f => ({ feature: f.feature, impact: f.importance }))} />
          </div>
        </div>
        <div className="lg:col-span-2 rounded-lg border border-brand-border bg-white p-6 shadow-sm min-h-[350px]">
          <h2 className="text-lg font-semibold mb-4 text-brand-primary">Recent Predictions</h2>
          <PredictionTable data={history} />
        </div>
      </div>
    </div>
  );
}
