import { useState, useEffect } from 'react'
import { getAlerts } from '../api/client'

export default function Alerts() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const load = () => {
    setLoading(true)
    getAlerts()
      .then(setData)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }

  useEffect(() => {
    load()
    const id = setInterval(load, 60_000)
    return () => clearInterval(id)
  }, [])

  if (loading && !data) return <div className="text-slate-400">Loading alerts...</div>
  if (error) return <p className="text-red-400">{error}</p>

  const alerts = data?.alerts || []
  return (
    <div>
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-2xl font-bold text-white">Alerts</h2>
        <button type="button" onClick={load} disabled={loading} className="px-4 py-2 bg-accent text-white rounded text-sm disabled:opacity-50">
          Refresh
        </button>
      </div>
      <div className="space-y-3">
        {alerts.length === 0 && <p className="text-slate-400">No alerts</p>}
        {alerts.map((a, i) => (
          <div key={i} className="rounded-lg border border-slate-700 p-4 bg-slate-800/50">
            <div className="flex flex-wrap gap-2 mb-2">
              <span className={`px-2 py-0.5 rounded text-xs font-medium ${
                a.level === 'ALERT' ? 'bg-red-600' : a.level === 'WARNING' ? 'bg-amber-600' : 'bg-slate-600'
              }`}>
                {a.level}
              </span>
              <span className={`px-2 py-0.5 rounded text-xs font-medium ${
                a.suggested_action === 'BUY' ? 'bg-green-600' : a.suggested_action === 'SHORT' ? 'bg-red-600' : a.suggested_action === 'WATCH' ? 'bg-blue-600' : 'bg-slate-600'
              }`}>
                {a.suggested_action || '—'}
              </span>
            </div>
            <h4 className="text-white font-medium">{a.full_summary || a.title}</h4>
            <p className="text-slate-400 text-sm mt-1">{a.reason} · {a.scope_name}</p>
            {a.body && <p className="text-slate-500 text-xs mt-1">{a.body.slice(0, 200)}{a.body.length > 200 ? '…' : ''}</p>}
            {a.article_url && (
              <a href={a.article_url} target="_blank" rel="noopener noreferrer" className="text-accent text-sm mt-2 inline-block">Read more</a>
            )}
          </div>
        ))}
      </div>
    </div>
  )
}
