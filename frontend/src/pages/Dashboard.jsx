import { useState } from 'react'
import { getDashboard } from '../api/client'

export default function Dashboard() {
  const [ticker, setTicker] = useState('')
  const [input, setInput] = useState('')
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const search = async () => {
    const t = (input || '').trim().toUpperCase()
    if (!t) return
    setTicker(t)
    setLoading(true)
    setError('')
    try {
      const res = await getDashboard(t)
      setData(res)
    } catch (e) {
      setError(e.message || 'Analysis failed')
      setData(null)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div>
      <h2 className="text-2xl font-bold text-white mb-4">Dashboard</h2>
      <div className="flex gap-2 mb-6">
        <input
          type="text"
          placeholder="Ticker (e.g. AAPL)"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && search()}
          className="bg-slate-700 text-white rounded px-4 py-2 w-48"
        />
        <button
          type="button"
          onClick={search}
          disabled={loading}
          className="px-4 py-2 bg-accent text-white rounded font-medium disabled:opacity-50"
        >
          {loading ? 'Analyzing...' : 'Search & Analyze'}
        </button>
      </div>
      {error && <p className="text-red-400 mb-4">{error}</p>}
      {data && (
        <div className="space-y-6">
          <div className="rounded-lg border border-slate-700 p-4 bg-slate-800/50">
            <h3 className="text-lg font-semibold text-white">{data.ticker} — {data.company_name}</h3>
            <p className="text-slate-400 text-sm">{data.sector} · {data.industry}</p>
            <p className={`text-xl font-bold mt-2 ${data.direction === 1 ? 'text-green-400' : 'text-red-400'}`}>
              {data.direction_label} ({(data.confidence * 100).toFixed(1)}% confidence)
            </p>
            <p className="text-slate-300 text-sm">Best model: {data.best_model} · Last close: ${Number(data.last_close).toFixed(2)}</p>
          </div>
          {data.multi_horizon && (
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              {Object.entries(data.multi_horizon).map(([label, v]) => (
                <div key={label} className="rounded-lg border border-slate-700 p-4 bg-slate-800/50">
                  <h4 className="text-slate-400 text-sm">{label}</h4>
                  <p className="text-white font-medium">{v?.direction === 1 ? 'Up' : 'Down'} · {v?.confidence != null ? `${(v.confidence * 100).toFixed(0)}%` : '—'}</p>
                  {v?.est_return != null && <p className="text-slate-400 text-xs">Est. return: {(v.est_return * 100).toFixed(2)}%</p>}
                </div>
              ))}
            </div>
          )}
          {data.valuation && (
            <div className="rounded-lg border border-slate-700 p-4 bg-slate-800/50">
              <h4 className="text-slate-300 font-medium">Valuation</h4>
              <p className="text-white">Verdict: {data.valuation.composite_verdict} · Fair value: ${data.valuation.composite_fair_value != null ? Number(data.valuation.composite_fair_value).toFixed(2) : '—'}</p>
            </div>
          )}
          {data.insider_flags?.length > 0 && (
            <div className="rounded-lg border border-slate-700 p-4 bg-slate-800/50">
              <h4 className="text-slate-300 font-medium">Insider alerts ({data.insider_flags.length})</h4>
              <ul className="text-sm text-slate-400 list-disc list-inside">
                {data.insider_flags.slice(0, 5).map((f, i) => (
                  <li key={i}>{f.reason} — {f.severity}</li>
                ))}
              </ul>
            </div>
          )}
          {data.news_items?.length > 0 && (
            <div className="rounded-lg border border-slate-700 p-4 bg-slate-800/50">
              <h4 className="text-slate-300 font-medium">Recent news</h4>
              <ul className="text-sm space-y-2">
                {data.news_items.slice(0, 5).map((n, i) => (
                  <li key={i}>
                    <a href={n.link} target="_blank" rel="noopener noreferrer" className="text-accent hover:underline">{n.title}</a>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
