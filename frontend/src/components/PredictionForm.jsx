import { useState } from 'react';
import { useNavigate } from 'react-router-dom';

const AIRLINES = [
  { code: 'AA', name: 'American Airlines' },
  { code: 'AS', name: 'Alaska Airlines' },
  { code: 'B6', name: 'JetBlue Airways' },
  { code: 'DL', name: 'Delta Air Lines' },
  { code: 'F9', name: 'Frontier Airlines' },
  { code: 'G4', name: 'Allegiant Air' },
  { code: 'HA', name: 'Hawaiian Airlines' },
  { code: 'NK', name: 'Spirit Airlines' },
  { code: 'OO', name: 'SkyWest Airlines' },
  { code: 'SY', name: 'Sun Country Airlines' },
  { code: 'UA', name: 'United Airlines' },
  { code: 'WN', name: 'Southwest Airlines' },
];

const AIRPORTS = [
  { code: 'ATL', name: 'Hartsfield-Jackson Atlanta' },
  { code: 'AUS', name: 'Austin-Bergstrom' },
  { code: 'BOS', name: 'Boston Logan' },
  { code: 'BWI', name: 'Baltimore/Washington' },
  { code: 'CLT', name: 'Charlotte Douglas' },
  { code: 'DCA', name: 'Ronald Reagan Washington' },
  { code: 'DEN', name: 'Denver International' },
  { code: 'DFW', name: 'Dallas/Fort Worth' },
  { code: 'DTW', name: 'Detroit Metropolitan' },
  { code: 'EWR', name: 'Newark Liberty' },
  { code: 'FLL', name: 'Fort Lauderdale' },
  { code: 'HNL', name: 'Honolulu' },
  { code: 'IAH', name: 'George Bush Houston' },
  { code: 'JFK', name: 'John F. Kennedy New York' },
  { code: 'LAS', name: 'Harry Reid Vegas' },
  { code: 'LAX', name: 'Los Angeles' },
  { code: 'LGA', name: 'LaGuardia New York' },
  { code: 'MCO', name: 'Orlando' },
  { code: 'MDW', name: 'Chicago Midway' },
  { code: 'MIA', name: 'Miami International' },
  { code: 'MSP', name: 'Minneapolis-St. Paul' },
  { code: 'ORD', name: "Chicago O'Hare" },
  { code: 'PDX', name: 'Portland International' },
  { code: 'PHL', name: 'Philadelphia' },
  { code: 'PHX', name: 'Phoenix Sky Harbor' },
  { code: 'SAN', name: 'San Diego' },
  { code: 'SEA', name: 'Seattle-Tacoma' },
  { code: 'SFO', name: 'San Francisco' },
  { code: 'SJU', name: 'Luis Muñoz Marín (San Juan)' },
  { code: 'SLC', name: 'Salt Lake City' },
  { code: 'STL', name: 'St. Louis Lambert' },
  { code: 'TPA', name: 'Tampa' },
].sort((a, b) => a.code.localeCompare(b.code));

export default function PredictionForm() {
  const navigate = useNavigate();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const [formData, setFormData] = useState({
    airline: 'DL',
    origin: 'JFK',
    dest: 'LAX',
    distance: 2475.0,
    day_of_week: 3,
    dep_delay: 0,
  });

  const handleChange = (e) => {
    const { name, value } = e.target;
    setFormData((prev) => ({
      ...prev,
      [name]: name === 'airline' || name === 'origin' || name === 'dest' ? value.toUpperCase() : Number(value)
    }));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      // We pass the local URL and let Result page fetch SHAP?
      // Actually, passing data via state in React Router is easier:
      navigate('/result', { state: { inputData: formData } });
    } catch (err) {
      setError(err.message || 'An error occurred');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="max-w-xl mx-auto rounded-lg border border-brand-border bg-brand-surface p-6 shadow-sm">
      {error && (
        <div className="mb-4 bg-brand-danger/10 border border-brand-danger/20 text-brand-danger px-4 py-3 rounded-md text-sm">
          {error}
        </div>
      )}
      <form onSubmit={handleSubmit} className="space-y-5">
        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="block text-sm font-medium text-brand-text-secondary mb-1">Airline</label>
            <select 
              required
              name="airline" 
              value={formData.airline} 
              onChange={handleChange}
              className="w-full border border-brand-border rounded-md px-3 py-2 text-sm focus:ring-1 focus:ring-brand-primary outline-none"
            >
              {AIRLINES.map((airline) => (
                <option key={airline.code} value={airline.code}>
                  {airline.code} - {airline.name}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-sm font-medium text-brand-text-secondary mb-1">Day of Week</label>
            <select 
              name="day_of_week" 
              value={formData.day_of_week} 
              onChange={handleChange}
              className="w-full border border-brand-border rounded-md px-3 py-2 text-sm focus:ring-1 focus:ring-brand-primary outline-none"
            >
              <option value={1}>Monday</option>
              <option value={2}>Tuesday</option>
              <option value={3}>Wednesday</option>
              <option value={4}>Thursday</option>
              <option value={5}>Friday</option>
              <option value={6}>Saturday</option>
              <option value={7}>Sunday</option>
            </select>
          </div>
        </div>

        <div className="h-px bg-brand-border w-full flex items-center justify-center relative my-4">
          <div className="bg-brand-surface px-3 absolute text-brand-text-secondary flex items-center">
            <svg className="w-4 h-4" fill="currentColor" viewBox="0 0 24 24">
               <path d="M21,16V14L13,9V3.5A1.5,1.5 0 0,0 11.5,2A1.5,1.5 0 0,0 10,3.5V9L2,14V16L10,13.5V19L8,20.5V22L11.5,21L15,22V20.5L13,19V13.5L21,16Z" />
            </svg>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="block text-sm font-medium text-brand-text-secondary mb-1">Origin Airport</label>
            <select 
              required
              name="origin" 
              value={formData.origin} 
              onChange={handleChange}
              className="w-full border border-brand-border rounded-md px-3 py-2 text-sm focus:ring-1 focus:ring-brand-primary outline-none"
            >
              {AIRPORTS.map((airport) => (
                <option key={airport.code} value={airport.code}>
                  {airport.code} - {airport.name}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-sm font-medium text-brand-text-secondary mb-1">Destination Airport</label>
            <select 
              required
              name="dest" 
              value={formData.dest} 
              onChange={handleChange}
              className="w-full border border-brand-border rounded-md px-3 py-2 text-sm focus:ring-1 focus:ring-brand-primary outline-none"
            >
              {AIRPORTS.map((airport) => (
                <option key={airport.code} value={airport.code}>
                  {airport.code} - {airport.name}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="block text-sm font-medium text-brand-text-secondary mb-1">Distance (miles)</label>
            <input 
              required
              type="number" 
              name="distance" 
              value={formData.distance} 
              onChange={handleChange}
              min={1}
              className="w-full border border-brand-border rounded-md px-3 py-2 text-sm focus:ring-1 focus:ring-brand-primary outline-none font-mono"
              placeholder="2475"
            />
          </div>
          <div>
            <label className="block text-sm font-medium text-brand-text-secondary mb-1">Dep. Delay (min)</label>
            <input 
              required
              type="number" 
              name="dep_delay" 
              value={formData.dep_delay} 
              onChange={handleChange}
              min={-60}
              className="w-full border border-brand-border rounded-md px-3 py-2 text-sm focus:ring-1 focus:ring-brand-primary outline-none font-mono"
              placeholder="0"
            />
          </div>
        </div>

        <div className="pt-4">
          <button 
            type="submit" 
            disabled={loading}
            className="w-full bg-brand-primary text-white hover:bg-[#152d54] rounded-md px-6 py-2.5 font-medium transition-colors flex justify-center items-center h-10"
          >
            {loading ? (
              <svg className="animate-spin h-5 w-5 text-white" viewBox="0 0 24 24">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none"></circle>
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
              </svg>
            ) : "Check Flight"}
          </button>
        </div>
      </form>
    </div>
  );
}
