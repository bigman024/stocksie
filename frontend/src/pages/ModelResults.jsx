import { useState } from 'react'
import { getModelResults } from '../api/client'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts'

export default function ModelResults() {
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
      const res = await getModelResults(t)
      setData(res)
    } catch (e) {
      setError(e.message || 'Failed')
      setData(null)
    } finally {
      setLoading(false)
    }
  }

  const chartData = data?.models?.map((m) => ({ name: m.name, accuracy: m.accuracy, f1: m.f1, precision: m.precision, recall: m.recall })) || []
  const fiData = data?.models?.find((m) => m.feature_importances)?.feature_importances
  const fiArr = fiData ? Object.entries(fiData).slice(0, 15).map(([name, val]) => ({ name: name.length > 20 ? name.slice(0, 20) + '…' : name, value: val })) : []

  return (
    <div>
      <h2 className="text-2xl font-bold text-white mb-4">Model Results</h2>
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
          {loading ? 'Loading...' : 'Analyze'}
        </button>
      </div>
      {error && <p className="text-red-400 mb-4">{error}</p>}
      {!data && !loading && !error && (
        <p className="text-slate-500 mb-4">Enter a ticker and click Analyze to see ML model metrics and feature importance.</p>
      )}
      {data && (
        <div className="space-y-6">
          <div className="rounded-lg border border-slate-700 p-4 bg-slate-800/50">
            <p className="text-white font-medium">{data.ticker} — Best: {data.best_model}</p>
            <p className="text-slate-400 text-sm">Direction: {data.direction === 1 ? 'Bullish' : 'Bearish'} · Confidence: {(data.confidence * 100).toFixed(1)}%</p>
          </div>
          <div className="rounded-lg border border-slate-700 p-4 bg-slate-800/50">
            <h3 className="text-lg font-semibold text-white mb-4">Model comparison</h3>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 8, right: 8, left: 8, bottom: 8 }}>
                  <XAxis dataKey="name" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <Tooltip contentStyle={{ background: '#1e293b', border: '1px solid #475569' }} />
                  <Bar dataKey="accuracy" fill="#3b82f6" name="Accuracy" radius={4} />
                  <Bar dataKey="f1" fill="#22c55e" name="F1" radius={4} />
                </BarChart>
              </ResponsiveContainer>
            </div>
            <table className="w-full text-sm mt-4">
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
                {data.models?.map((m, i) => (
                  <tr key={i}>
                    <td className="py-2 text-white">{m.name}</td>
                    <td className="py-2 text-right text-slate-300">{(m.accuracy * 100).toFixed(2)}%</td>
                    <td className="py-2 text-right text-slate-300">{(m.precision * 100).toFixed(2)}%</td>
                    <td className="py-2 text-right text-slate-300">{(m.recall * 100).toFixed(2)}%</td>
                    <td className="py-2 text-right text-slate-300">{(m.f1 * 100).toFixed(2)}%</td>
                    <td className="py-2 text-right text-slate-300">{(m.roc_auc * 100).toFixed(2)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {fiArr.length > 0 && (
            <div className="rounded-lg border border-slate-700 p-4 bg-slate-800/50">
              <h3 className="text-lg font-semibold text-white mb-4">Feature importance (top 15)</h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={fiArr} layout="vertical" margin={{ left: 120 }}>
                    <XAxis type="number" tick={{ fill: '#94a3b8' }} />
                    <YAxis type="category" dataKey="name" tick={{ fill: '#94a3b8', fontSize: 10 }} width={115} />
                    <Tooltip contentStyle={{ background: '#1e293b', border: '1px solid #475569' }} />
                    <Bar dataKey="value" fill="#6366f1" radius={4} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
