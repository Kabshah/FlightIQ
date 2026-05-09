import { Link, useLocation } from 'react-router-dom';

export default function Navbar() {
  const location = useLocation();

  return (
    <nav className="border-b border-brand-border bg-brand-surface">
      <div className="max-w-6xl mx-auto px-4 h-16 flex items-center justify-between">
        <Link to="/" className="flex items-center gap-2 text-brand-primary">
          <svg className="w-6 h-6" fill="currentColor" viewBox="0 0 24 24">
            <path d="M21,16V14L13,9V3.5A1.5,1.5 0 0,0 11.5,2A1.5,1.5 0 0,0 10,3.5V9L2,14V16L10,13.5V19L8,20.5V22L11.5,21L15,22V20.5L13,19V13.5L21,16Z" />
          </svg>
          <span className="font-semibold text-lg tracking-tight">FlightIQ</span>
        </Link>
        <div className="flex gap-6">
          <Link 
            to="/" 
            className={`text-sm font-medium transition-colors ${location.pathname === '/' || location.pathname === '/result' ? 'text-brand-primary' : 'text-brand-text-secondary hover:text-brand-primary'}`}
          >
            Predict
          </Link>
          <Link 
            to="/dashboard" 
            className={`text-sm font-medium transition-colors ${location.pathname === '/dashboard' ? 'text-brand-primary' : 'text-brand-text-secondary hover:text-brand-primary'}`}
          >
            Dashboard
          </Link>
        </div>
      </div>
    </nav>
  );
}
