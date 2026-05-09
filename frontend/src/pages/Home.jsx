import PredictionForm from '../components/PredictionForm';

export default function Home() {
  return (
    <div className="py-6">
      <div className="text-center mb-10">
        <h1 className="text-3xl font-semibold mb-3 tracking-tight">Flight Delay Prediction</h1>
        <p className="text-brand-text-secondary max-w-2xl mx-auto">
          Enter flight details below to evaluate the probability of a delay &gt;15 minutes. 
          Powered by XGBoost and LightGBM models trained on BTS On-Time Performance data.
        </p>
      </div>
      <PredictionForm />
    </div>
  );
}
