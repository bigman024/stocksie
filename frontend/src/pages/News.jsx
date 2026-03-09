import { useState, useEffect } from 'react'
import { getNews } from '../api/client'

export default function News() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const load = () => {
    setLoading(true)
    getNews()
      .then(setData)
      .catch((e) => setError(e.message || 'Failed to load news'))
      .finally(() => setLoading(false))
  }

  useEffect(() => {
    load()
    const id = setInterval(load, 300_000)
    return () => clearInterval(id)
  }, [])

  if (loading && !data) return <div className="text-slate-400">Loading market news...</div>
  if (error) return <p className="text-red-400">{error}</p>
  if (!data) return null

  const { headlines = [], recommendation = {} } = data
  const { consider_invest = [], consider_short = [], avoid = [], summary = '' } = recommendation

  return (
    <div>
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-2xl font-bold text-white">Market News</h2>
        <button type="button" onClick={load} disabled={loading} className="px-4 py-2 bg-accent text-white rounded text-sm disabled:opacity-50">
          Refresh
        </button>
      </div>

      {summary && (
        <div className="rounded-lg border border-slate-700 p-4 bg-slate-800/50 mb-6">
          <h3 className="text-slate-300 font-medium mb-2">Recommendation</h3>
          <p className="text-white">{summary}</p>
          <div className="flex flex-wrap gap-4 mt-3 text-sm">
            {consider_invest.length > 0 && (
              <span className="text-green-400">Consider: {consider_invest.join(', ')}</span>
            )}
            {consider_short.length > 0 && (
              <span className="text-red-400">Short: {consider_short.join(', ')}</span>
            )}
            {avoid.length > 0 && (
              <span className="text-amber-400">Avoid: {avoid.join(', ')}</span>
            )}
          </div>
        </div>
      )}

      <h3 className="text-lg font-semibold text-white mb-2">Headlines</h3>
      <div className="space-y-3">
        {headlines.length === 0 && <p className="text-slate-400">No headlines</p>}
        {headlines.map((h, i) => (
          <div key={i} className="rounded-lg border border-slate-700 p-4 bg-slate-800/50 hover:border-slate-600">
            <div className="flex flex-wrap gap-2 mb-1">
              <span className={`px-2 py-0.5 rounded text-xs ${
                h.impact === 'bullish' ? 'bg-green-600' : h.impact === 'bearish' ? 'bg-red-600' : 'bg-slate-600'
              }`}>
                {h.impact || 'neutral'}
              </span>
              {h.source && <span className="text-slate-500 text-xs">{h.source}</span>}
            </div>
            <a href={h.url} target="_blank" rel="noopener noreferrer" className="text-white font-medium hover:text-accent block">
              {h.title}
            </a>
            {h.summary && <p className="text-slate-400 text-sm mt-1">{h.summary}</p>}
            {h.published_at && <p className="text-slate-500 text-xs mt-1">{h.published_at}</p>}
          </div>
        ))}
      </div>
    </div>
  )
}
