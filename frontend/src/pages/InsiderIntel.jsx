import { useState } from 'react'
import { getInsider } from '../api/client'

export default function InsiderIntel() {
  const [ticker, setTicker] = useState('')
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
      const res = await getInsider(t)
      setData(res)
    } catch (e) {
      setError(e.message || 'Failed')
      setData(null)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div>
      <h2 className="text-2xl font-bold text-white mb-4">Insider Intel</h2>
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
          {loading ? 'Loading...' : 'Search'}
        </button>
      </div>
      {error && <p className="text-red-400 mb-4">{error}</p>}
      {data && (
        <div className="space-y-6">
          {data.suspicious_flags?.length > 0 && (
            <div className="rounded-lg border border-slate-700 p-4 bg-slate-800/50">
              <h3 className="text-lg font-semibold text-white mb-2">Suspicious activity ({data.suspicious_flags.length})</h3>
              <ul className="space-y-2">
                {data.suspicious_flags.map((f, i) => (
                  <li key={i} className="text-sm">
                    <span className={`px-2 py-0.5 rounded ${f.severity === 'CRITICAL' ? 'bg-red-600' : f.severity === 'HIGH' ? 'bg-amber-600' : 'bg-slate-600'}`}>{f.severity}</span>
                    {' '}{f.reason} — {f.insider_name} ({f.date})
                  </li>
                ))}
              </ul>
            </div>
          )}
          <div className="rounded-lg border border-slate-700 overflow-hidden">
            <h3 className="text-lg font-semibold text-white p-4 bg-slate-800/50">Transactions</h3>
            <table className="w-full text-sm">
              <thead className="bg-slate-800 text-slate-300">
                <tr>
                  <th className="px-4 py-2 text-left">Date</th>
                  <th className="px-4 py-2 text-left">Insider</th>
                  <th className="px-4 py-2 text-left">Type</th>
                  <th className="px-4 py-2 text-right">Value</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-700">
                {(data.transactions || []).slice(0, 50).map((tx, i) => (
                  <tr key={i}>
                    <td className="px-4 py-2">{tx.date}</td>
                    <td className="px-4 py-2">{tx.insider_name}</td>
                    <td className="px-4 py-2">{tx.transaction_type}</td>
                    <td className="px-4 py-2 text-right">{tx.value != null ? `$${Number(tx.value).toLocaleString()}` : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}
