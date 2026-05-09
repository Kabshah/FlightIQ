import { useEffect, useState } from 'react';
import { useLocation, useNavigate, Link } from 'react-router-dom';
import { explainPrediction } from '../api/client';
import ResultCard from '../components/ResultCard';
import ShapChart from '../components/ShapChart';

export default function Result() {
  const location = useLocation();
  const navigate = useNavigate();
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!location.state?.inputData) {
      navigate('/');
      return;
    }

    const fetchData = async () => {
      try {
        const res = await explainPrediction(location.state.inputData);
        setData(res);
      } catch (err) {
        setError(err.response?.data?.detail || err.message || 'Error fetching prediction');
      } finally {
        setLoading(false);
      }
    };

    fetchData();
  }, [location.state, navigate]);

  if (loading) {
    return (
      <div className="flex flex-col items-center justify-center py-20 min-h-[50vh]">
        <svg className="animate-spin h-8 w-8 text-brand-primary mb-4" viewBox="0 0 24 24">
          <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none"></circle>
          <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
        </svg>
        <p className="text-brand-text-secondary">Analyzing flight patterns...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="max-w-2xl mx-auto mt-10 p-6 bg-white border border-brand-border rounded-lg shadow-sm text-center">
        <h2 className="text-xl font-semibold text-brand-danger mb-2">Prediction Failed</h2>
        <p className="text-brand-text-secondary mb-6">{error}</p>
        <Link to="/" className="border border-brand-primary text-brand-primary rounded-md px-6 py-2.5 font-medium hover:bg-brand-bg transition-colors">
          Return Home
        </Link>
      </div>
    );
  }

  if (!data) return null;

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between mb-6">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Prediction Results</h1>
          <p className="text-sm text-brand-text-secondary mt-1">
            Flight: {location.state.inputData.airline} {location.state.inputData.origin} → {location.state.inputData.dest}
          </p>
        </div>
        <Link to="/" className="border border-brand-border text-brand-text-primary rounded-md px-4 py-2 text-sm font-medium hover:bg-brand-bg bg-white shadow-sm transition-colors">
          New Search
        </Link>
      </div>
      
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6 items-stretch">
        <ResultCard data={data} />
        <div className="rounded-lg border border-brand-border bg-white p-6 shadow-sm flex flex-col h-full">
          <h2 className="text-lg font-semibold mb-4 text-brand-primary">Key Factors</h2>
          <div className="flex-1 min-h-[250px]">
            <ShapChart data={data.top_reasons} />
          </div>
        </div>
      </div>
    </div>
  );
}
