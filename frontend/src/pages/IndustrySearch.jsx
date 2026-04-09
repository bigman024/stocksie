import { useState } from 'react'
import { Link } from 'react-router-dom'
import { industrySearch } from '../api/client'

const SUGGESTIONS = [
  'Trending Industries',
  'AI Stocks',
  'Quantum Computing',
  'Cybersecurity',
  'Electric Vehicles',
  'Semiconductors',
  'Renewable Energy',
  'Biotech',
  'Defense',
  'Crypto & Blockchain',
  'Cloud Computing',
  'Nuclear Energy',
]

function ChangeTag({ value }) {
  if (value == null) return <span className="text-slate-500">—</span>
  const positive = value >= 0
  return (
    <span className={positive ? 'text-green-400' : 'text-red-400'}>
      {positive ? '+' : ''}{value.toFixed(2)}%
    </span>
  )
}

function ThemeCard({ theme }) {
  const [expanded, setExpanded] = useState(true)

  return (
    <div className="bg-slate-800 border border-slate-700 rounded-lg mb-4">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        className="w-full flex items-center justify-between px-4 py-3 text-left"
      >
        <div>
          <span className="font-semibold text-white text-base">{theme.name}</span>
          <span className="ml-3 text-slate-400 text-sm">{theme.description}</span>
        </div>
        <div className="flex items-center gap-3 ml-4 shrink-0">
          {theme.week_change_pct != null && (
            <span className="text-sm font-medium">
              <ChangeTag value={theme.week_change_pct} />
            </span>
          )}
          <span className="text-slate-400 text-lg">{expanded ? '▲' : '▼'}</span>
        </div>
      </button>

      {expanded && (
        <div className="overflow-x-auto border-t border-slate-700">
          <table className="w-full text-sm">
            <thead className="bg-slate-900 text-slate-400">
              <tr>
                <th className="px-4 py-2 text-left font-medium">Ticker</th>
                <th className="px-4 py-2 text-left font-medium">Company</th>
                <th className="px-4 py-2 text-right font-medium">Price</th>
                <th className="px-4 py-2 text-right font-medium">1d Change</th>
                <th className="px-4 py-2 text-left font-medium">Analyze</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-700">
              {theme.stocks.map((s) => (
                <tr key={s.ticker} className="hover:bg-slate-700/40">
                  <td className="px-4 py-2 font-mono font-semibold text-accent">{s.ticker}</td>
                  <td className="px-4 py-2 text-slate-300">{(s.name || s.ticker).slice(0, 30)}</td>
                  <td className="px-4 py-2 text-right text-slate-200">
                    {s.price != null ? `$${s.price.toFixed(2)}` : '—'}
                  </td>
                  <td className="px-4 py-2 text-right">
                    <ChangeTag value={s.change_pct} />
                  </td>
                  <td className="px-4 py-2">
                    <Link
                      to={`/dashboard?ticker=${encodeURIComponent(s.ticker)}`}
                      className="text-xs px-2 py-1 bg-slate-700 hover:bg-accent rounded text-slate-300 hover:text-white transition"
                    >
                      Full analysis →
                    </Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

export default function IndustrySearch() {
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [data, setData] = useState(null)

  const search = async (query) => {
    const q = (query ?? input).trim()
    if (!q) return
    setLoading(true)
    setError('')
    setData(null)
    try {
      const res = await industrySearch(q)
      setData(res)
    } catch (e) {
      setError(e.message || 'Search failed')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div>
      <h2 className="text-2xl font-bold text-white mb-1">Industry Search</h2>
      <p className="text-slate-400 text-sm mb-5">
        Search a theme like <span className="text-slate-300">"quantum computing stocks"</span> or{' '}
        <span className="text-slate-300">"trending industries"</span> to see related stocks.
      </p>

      {/* Search bar */}
      <div className="flex gap-2 mb-4">
        <input
          type="text"
          placeholder='e.g. "quantum computing stocks" or "trending industries"'
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && search()}
          className="bg-slate-700 text-white rounded px-4 py-2 flex-1 max-w-xl placeholder-slate-500"
        />
        <button
          type="button"
          onClick={() => search()}
          disabled={loading || !input.trim()}
          className="px-5 py-2 bg-accent text-white rounded font-medium disabled:opacity-50"
        >
          {loading ? 'Searching...' : 'Search'}
        </button>
      </div>

      {/* Quick suggestion chips */}
      <div className="flex flex-wrap gap-2 mb-6">
        {SUGGESTIONS.map((s) => (
          <button
            key={s}
            type="button"
            onClick={() => { setInput(s); search(s) }}
            disabled={loading}
            className="px-3 py-1 bg-slate-700 hover:bg-slate-600 text-slate-300 text-sm rounded-full transition disabled:opacity-50"
          >
            {s}
          </button>
        ))}
      </div>

      {error && <p className="text-red-400 mb-4">{error}</p>}

      {loading && (
        <div className="text-slate-400 text-sm mb-4">Fetching live prices...</div>
      )}

      {data && !loading && (
        <>
          {data.is_trending && (
            <p className="text-slate-400 text-sm mb-4">
              Showing all industries ranked by today&apos;s price change.
            </p>
          )}
          {data.themes.length === 0 ? (
            <p className="text-slate-500">No matching industry found for &quot;{data.query}&quot;. Try a different term.</p>
          ) : (
            data.themes.map((theme) => <ThemeCard key={theme.id} theme={theme} />)
          )}
        </>
      )}
    </div>
  )
}
