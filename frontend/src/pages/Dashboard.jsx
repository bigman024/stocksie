import { useState, useEffect } from 'react'
import { useSearchParams, Link } from 'react-router-dom'
import { getDashboard, getRelationships } from '../api/client'

function ChangeTag({ value }) {
  if (value == null) return <span className="text-slate-500">—</span>
  const pos = value >= 0
  return (
    <span className={pos ? 'text-green-400' : 'text-red-400'}>
      {pos ? '+' : ''}{value.toFixed(2)}%
    </span>
  )
}

function StockListRow({ stock }) {
  return (
    <li className="flex items-center justify-between py-3 px-4 hover:bg-slate-700/40 transition gap-4">
      <div className="min-w-0 flex-1">
        <div className="flex items-center gap-2 flex-wrap">
          <span className="font-mono font-bold text-accent">{stock.ticker}</span>
          <span className="text-white text-sm truncate">{(stock.name || stock.ticker).slice(0, 45)}</span>
        </div>
        {stock.industry && (
          <p className="text-slate-500 text-xs mt-0.5">{stock.industry}</p>
        )}
      </div>
      <div className="text-right shrink-0">
        <p className="text-slate-100 font-medium">{stock.price != null ? `$${stock.price.toFixed(2)}` : '—'}</p>
        <ChangeTag value={stock.change_pct} />
      </div>
      <Link
        to={`/dashboard?ticker=${encodeURIComponent(stock.ticker)}`}
        className="text-xs px-3 py-1.5 bg-slate-600 hover:bg-accent rounded text-slate-300 hover:text-white transition shrink-0 font-medium"
      >
        Analyze →
      </Link>
    </li>
  )
}

function RelationshipsSection({ ticker }) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    if (!ticker) return
    setLoading(true)
    setError('')
    setData(null)
    getRelationships(ticker)
      .then(setData)
      .catch((e) => setError(e.message || 'Failed to load relationships'))
      .finally(() => setLoading(false))
  }, [ticker])

  const sections = [
    { key: 'suppliers', badge: 'SELLS TO', badgeColor: 'bg-green-700 text-green-100', label: 'Companies that buy from ' + ticker },
    { key: 'customers', badge: 'BUYS FROM', badgeColor: 'bg-blue-700 text-blue-100', label: 'Companies that sell to ' + ticker },
    { key: 'peers', badge: 'COMPETITORS', badgeColor: 'bg-slate-600 text-slate-200', label: 'Industry peers' },
    { key: 'partners', badge: 'RELATED', badgeColor: 'bg-purple-700 text-purple-100', label: 'Related companies' },
  ]

  return (
    <div className="rounded-lg border border-slate-600 bg-slate-800 overflow-hidden">
      <div className="px-4 py-3 bg-slate-700 border-b border-slate-600">
        <h3 className="text-white font-bold text-base">Related Companies &amp; Business Partners</h3>
      </div>

      {loading && (
        <p className="px-4 py-3 text-slate-400 text-sm">Loading…</p>
      )}
      {error && (
        <p className="px-4 py-3 text-red-400 text-sm">{error}</p>
      )}

      {data && sections.map(({ key, badge, badgeColor, label }) => {
        const list = data[key]
        if (!list || list.length === 0) return null
        return (
          <div key={key} className="border-b border-slate-700 last:border-b-0">
            <div className="px-4 py-2 flex items-center gap-2 bg-slate-750">
              <span className={`text-xs font-bold px-2 py-0.5 rounded ${badgeColor}`}>{badge}</span>
              <span className="text-slate-400 text-xs">{label}</span>
            </div>
            <ul className="divide-y divide-slate-700/60">
              {list.map((s) => (
                <li key={s.ticker} className="flex items-center gap-3 px-4 py-2.5 hover:bg-slate-700/40 transition">
                  <span className="font-mono font-bold text-accent w-16 shrink-0">{s.ticker}</span>
                  <span className="text-slate-300 text-sm flex-1 truncate">{s.name || s.ticker}</span>
                  <span className="text-slate-100 text-sm shrink-0 w-20 text-right">{s.price != null ? `$${s.price.toFixed(2)}` : '—'}</span>
                  <ChangeTag value={s.change_pct} />
                  <Link
                    to={`/dashboard?ticker=${encodeURIComponent(s.ticker)}`}
                    className="text-xs px-2 py-1 bg-slate-600 hover:bg-accent rounded text-slate-300 hover:text-white transition shrink-0"
                  >
                    View →
                  </Link>
                </li>
              ))}
            </ul>
          </div>
        )
      })}

      {data && sections.every(({ key }) => !data[key] || data[key].length === 0) && (
        <p className="px-4 py-3 text-slate-500 text-sm">No relationship data found for {ticker}.</p>
      )}
    </div>
  )
}

export default function Dashboard() {
  const [searchParams] = useSearchParams()
  const tickerFromUrl = (searchParams.get('ticker') || '').trim().toUpperCase()
  const [input, setInput] = useState(tickerFromUrl || '')
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [activeTicker, setActiveTicker] = useState(tickerFromUrl || '')

  useEffect(() => {
    if (tickerFromUrl && input !== tickerFromUrl) setInput(tickerFromUrl)
  }, [tickerFromUrl])

  useEffect(() => {
    if (!tickerFromUrl || (data?.ticker === tickerFromUrl) || loading) return
    setInput(tickerFromUrl)
    setActiveTicker(tickerFromUrl)
    let cancelled = false
    setLoading(true)
    setError('')
    getDashboard(tickerFromUrl)
      .then((res) => { if (!cancelled) setData(res) })
      .catch((e) => { if (!cancelled) setError(e.message || 'Analysis failed') })
      .finally(() => { if (!cancelled) setLoading(false) })
    return () => { cancelled = true }
  }, [tickerFromUrl])

  const search = async () => {
    const t = (input || '').trim().toUpperCase()
    if (!t) return
    setActiveTicker(t)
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
      <p className="text-slate-400 text-sm mb-4">Full analysis: ML prediction, valuation, insider alerts, news, and business relationships.</p>
      <div className="flex gap-2 mb-6">
        <input
          type="text"
          placeholder="Ticker (e.g. AAPL, MSFT)"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && search()}
          className="bg-slate-700 text-white rounded px-4 py-2 w-52"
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
            <p className="text-slate-300 text-sm mt-1">Best model: {data.best_model} · Last close: ${Number(data.last_close).toFixed(2)}</p>
          </div>

          <RelationshipsSection ticker={data.ticker} />

          {data.multi_horizon && Object.keys(data.multi_horizon).length > 0 && (
            <div className="rounded-lg border border-slate-700 p-4 bg-slate-800/50">
              <h4 className="text-slate-300 font-medium mb-3">Multi-horizon forecast</h4>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                {Object.entries(data.multi_horizon).map(([label, v]) => (
                  v && (
                    <div key={label} className="bg-slate-700/50 rounded p-3">
                      <h5 className="text-slate-400 text-sm">{label}</h5>
                      <p className="text-white font-medium">{v.direction === 1 ? 'Up' : 'Down'} · {v.confidence != null ? `${(v.confidence * 100).toFixed(0)}%` : '—'}</p>
                      {v.est_return != null && <p className="text-slate-400 text-xs">Est. return: {(v.est_return * 100).toFixed(2)}%</p>}
                    </div>
                  )
                ))}
              </div>
            </div>
          )}

          {data.model_results && Object.keys(data.model_results).length > 0 && (
            <div className="rounded-lg border border-slate-700 p-4 bg-slate-800/50">
              <h4 className="text-slate-300 font-medium mb-3">Model performance</h4>
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="text-slate-400">
                      <th className="text-left py-2">Model</th>
                      <th className="text-right py-2">Accuracy</th>
                      <th className="text-right py-2">Precision</th>
                      <th className="text-right py-2">Recall</th>
                      <th className="text-right py-2">F1</th>
                      <th className="text-right py-2">ROC AUC</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-700">
                    {Object.entries(data.model_results).map(([name, r]) => (
                      <tr key={name}>
                        <td className="py-2 text-white">{name}</td>
                        <td className="py-2 text-right text-slate-300">{(r.accuracy * 100).toFixed(2)}%</td>
                        <td className="py-2 text-right text-slate-300">{(r.precision * 100).toFixed(2)}%</td>
                        <td className="py-2 text-right text-slate-300">{(r.recall * 100).toFixed(2)}%</td>
                        <td className="py-2 text-right text-slate-300">{(r.f1 * 100).toFixed(2)}%</td>
                        <td className="py-2 text-right text-slate-300">{(r.roc_auc * 100).toFixed(2)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {data.valuation && (
            <div className="rounded-lg border border-slate-700 p-4 bg-slate-800/50">
              <h4 className="text-slate-300 font-medium mb-2">Valuation</h4>
              <p className="text-white">Verdict: {data.valuation.composite_verdict} · Fair value: ${data.valuation.composite_fair_value != null ? Number(data.valuation.composite_fair_value).toFixed(2) : '—'}</p>
              {data.valuation.composite_premium_pct != null && (
                <p className="text-slate-400 text-sm">Premium: {data.valuation.composite_premium_pct > 0 ? '+' : ''}{data.valuation.composite_premium_pct.toFixed(1)}%</p>
              )}
            </div>
          )}

          <div className="rounded-lg border border-slate-700 p-4 bg-slate-800/50">
            <h4 className="text-slate-300 font-medium mb-2">Insider alerts</h4>
            {!data.insider_flags || data.insider_flags.length === 0 ? (
              <p className="text-slate-400 text-sm">No suspicious insider activity detected.</p>
            ) : (
              <ul className="text-sm text-slate-300 list-disc list-inside space-y-1">
                {data.insider_flags.slice(0, 8).map((f, i) => (
                  <li key={i}><span className={`px-1.5 py-0.5 rounded text-xs ${f.severity === 'CRITICAL' ? 'bg-red-600' : f.severity === 'HIGH' ? 'bg-amber-600' : 'bg-slate-600'}`}>{f.severity}</span> {f.reason} — {f.insider_name}</li>
                ))}
              </ul>
            )}
          </div>

          <div className="rounded-lg border border-slate-700 p-4 bg-slate-800/50">
            <h4 className="text-slate-300 font-medium mb-2">Recent news</h4>
            {!data.news_items || data.news_items.length === 0 ? (
              <p className="text-slate-400 text-sm">No recent headlines for this ticker.</p>
            ) : (
              <ul className="text-sm space-y-2">
                {data.news_items.slice(0, 8).map((n, i) => (
                  <li key={i}>
                    <a href={n.link} target="_blank" rel="noopener noreferrer" className="text-accent hover:underline">{n.title}</a>
                    {n.summary && <p className="text-slate-500 text-xs mt-0.5">{n.summary.slice(0, 120)}…</p>}
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}
      {!data && !loading && !error && (
        <p className="text-slate-500">Enter a ticker and click Search &amp; Analyze to see full analysis (ML, valuation, insider, news, relationships).</p>
      )}
    </div>
  )
}
