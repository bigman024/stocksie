import { useState } from 'react'
import { getValuation } from '../api/client'

export default function Valuation() {
  const [input, setInput] = useState('')
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const search = async () => {
    const t = (input || '').trim().toUpperCase()
    if (!t) return
    setLoading(true)
    setError('')
    try {
      const res = await getValuation(t)
      setData(res)
    } catch (e) {
      setError(e.message || 'Failed')
      setData(null)
    } finally {
      setLoading(false)
    }
  }

  const methods = data ? [data.pe_analysis, data.peg_analysis, data.pb_analysis, data.dcf_analysis, data.graham_analysis].filter(Boolean) : []

  return (
    <div>
      <h2 className="text-2xl font-bold text-white mb-4">Valuation</h2>
      <div className="flex gap-2 mb-6">
        <input
          type="text"
          placeholder="Ticker"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && search()}
          className="bg-slate-700 text-white rounded px-4 py-2 w-40"
        />
        <button type="button" onClick={search} disabled={loading} className="px-4 py-2 bg-accent text-white rounded font-medium disabled:opacity-50">
          {loading ? 'Loading...' : 'Get valuation'}
        </button>
      </div>
      {error && <p className="text-red-400 mb-4">{error}</p>}
      {!data && !loading && !error && (
        <p className="text-slate-500 mb-4">Enter a ticker to see 5-method valuation (P/E, PEG, P/B, DCF, Graham).</p>
      )}
      {data && (
        <div className="space-y-6">
          <div className={`rounded-lg border-2 p-4 ${
            data.composite_verdict?.toLowerCase().includes('overvalued') ? 'border-red-500 bg-red-900/20' :
            data.composite_verdict?.toLowerCase().includes('undervalued') ? 'border-green-500 bg-green-900/20' :
            'border-slate-600 bg-slate-800/50'
          }`}>
            <h3 className="text-xl font-bold text-white">{data.ticker} — {data.company_name}</h3>
            <p className="text-slate-300 mt-1">Current: ${Number(data.current_price).toFixed(2)} · Fair value: ${data.composite_fair_value != null ? Number(data.composite_fair_value).toFixed(2) : '—'}</p>
            <p className="text-lg font-semibold mt-2">{data.composite_verdict}</p>
            {data.composite_premium_pct != null && (
              <p className="text-slate-400 text-sm">Premium: {data.composite_premium_pct > 0 ? '+' : ''}{data.composite_premium_pct.toFixed(1)}%</p>
            )}
            {data.composite_confidence && <p className="text-slate-500 text-xs mt-1">Confidence: {data.composite_confidence}</p>}
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {methods.map((m, i) => (
              <div key={i} className="rounded-lg border border-slate-700 p-4 bg-slate-800/50">
                <h4 className="text-white font-medium">{m.name}</h4>
                <p className="text-slate-400 text-sm mt-1">{m.verdict}</p>
                {m.fair_value != null && <p className="text-slate-300 text-sm">Fair value: ${Number(m.fair_value).toFixed(2)}</p>}
                {m.premium_pct != null && <p className="text-slate-400 text-xs">Premium: {(m.premium_pct).toFixed(1)}%</p>}
                {m.explanation && <p className="text-slate-500 text-xs mt-2">{m.explanation.slice(0, 120)}…</p>}
              </div>
            ))}
          </div>
          {data.report_text && (
            <pre className="rounded-lg border border-slate-700 p-4 bg-slate-800/50 text-slate-300 text-xs whitespace-pre-wrap overflow-x-auto">
              {data.report_text}
            </pre>
          )}
        </div>
      )}
    </div>
  )
}
