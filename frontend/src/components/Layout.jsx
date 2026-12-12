import { NavLink, Outlet } from 'react-router-dom'
import { IS_DEMO, DEMO_TICKERS } from '../api/client'

const nav = [
  { to: '/', label: 'Screener' },
  { to: '/dashboard', label: 'Dashboard' },
  { to: '/industries', label: 'Industry Search' },
  { to: '/market', label: 'Market & Sectors' },
  { to: '/alerts', label: 'Alerts' },
  { to: '/news', label: 'News' },
  { to: '/insider', label: 'Insider Intel' },
  { to: '/model', label: 'Model Results' },
  { to: '/valuation', label: 'Valuation' },
]

export default function Layout() {
  return (
    <div className="min-h-screen flex flex-col">
      {IS_DEMO && (
        <div className="bg-amber-500/15 border-b border-amber-500/40 text-amber-200 text-xs sm:text-sm text-center px-4 py-2">
          Demo version: showing saved output from the real Python/ML backend. Try tickers {DEMO_TICKERS.join(', ')}.
        </div>
      )}
      <header className="bg-slate-800 border-b border-slate-700 px-4 py-3">
        <div className="flex items-center justify-between max-w-7xl mx-auto">
          <h1 className="text-xl font-bold text-white">Stocksie</h1>
          <nav className="flex gap-1 flex-wrap">
            {nav.map(({ to, label }) => (
              <NavLink
                key={to}
                to={to}
                className={({ isActive }) =>
                  `px-3 py-2 rounded text-sm font-medium transition ${
                    isActive
                      ? 'bg-accent text-white'
                      : 'text-slate-300 hover:bg-slate-700 hover:text-white'
                  }`
                }
              >
                {label}
              </NavLink>
            ))}
          </nav>
        </div>
      </header>
      <main className="flex-1 p-4 max-w-7xl w-full mx-auto">
        <Outlet />
      </main>
    </div>
  )
}
