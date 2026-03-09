import { useState, useEffect } from 'react'
import { getMarket } from '../api/client'

export default function MarketSectors() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const load = () => {
    setLoading(true)
    setError('')
    getMarket()
      .then(setData)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }

  useEffect(() => {
    load()
  }, [])

  if (loading && !data) return <div className="text-slate-400">Loading market data...</div>
  if (error && !data) return <p className="text-red-400">{error}</p>
  if (!data) return null

  const { stock, bond, sectors } = data
  return (
    <div>
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-2xl font-bold text-white">Market & Sectors</h2>
        <button type="button" onClick={load} disabled={loading} className="px-4 py-2 bg-accent text-white rounded text-sm disabled:opacity-50">Refresh</button>
      </div>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mb-6">
        <div className="rounded-lg border border-slate-700 p-4 bg-slate-800/50">
          <h3 className="text-slate-400 text-sm">Stocks</h3>
          <p className={`text-xl font-bold ${stock?.sentiment === 'Bullish' ? 'text-green-400' : stock?.sentiment === 'Bearish' ? 'text-red-400' : 'text-slate-300'}`}>
            {stock?.sentiment || '—'} {stock?.pct_change != null ? `${stock.pct_change > 0 ? '+' : ''}${stock.pct_change}%` : ''}
          </p>
        </div>
        <div className="rounded-lg border border-slate-700 p-4 bg-slate-800/50">
          <h3 className="text-slate-400 text-sm">Bonds</h3>
          <p className={`text-xl font-bold ${bond?.sentiment === 'Bullish' ? 'text-green-400' : bond?.sentiment === 'Bearish' ? 'text-red-400' : 'text-slate-300'}`}>
            {bond?.sentiment || '—'} {bond?.pct_change != null ? `${bond.pct_change > 0 ? '+' : ''}${bond.pct_change}%` : ''}
          </p>
        </div>
      </div>
      <h3 className="text-lg font-semibold text-white mb-2">Sectors</h3>
      <div className="overflow-x-auto rounded-lg border border-slate-700">
        <table className="w-full text-sm">
          <thead className="bg-slate-800 text-slate-300">
            <tr>
              <th className="px-4 py-2 text-left">Sector</th>
              <th className="px-4 py-2 text-left">Ticker</th>
              <th className="px-4 py-2 text-right">Change %</th>
              <th className="px-4 py-2 text-left">Sentiment</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-700">
            {(sectors || []).map((s, i) => (
              <tr key={i} className="hover:bg-slate-800/50">
                <td className="px-4 py-2">{s.name}</td>
                <td className="px-4 py-2">{s.ticker}</td>
                <td className="px-4 py-2 text-right">{s.pct_change != null ? `${s.pct_change > 0 ? '+' : ''}${s.pct_change}%` : '—'}</td>
                <td className={`px-4 py-2 ${s.sentiment === 'Bullish' ? 'text-green-400' : s.sentiment === 'Bearish' ? 'text-red-400' : ''}`}>{s.sentiment || '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
