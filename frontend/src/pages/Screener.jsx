import { useState, useEffect, useCallback } from 'react'
import { startScreener, getScreenerResults, subscribeScreenerStream } from '../api/client'
import StockTable from '../components/StockTable'
import SignalBadge from '../components/SignalBadge'
import LoadingBar from '../components/LoadingBar'

const SIGNAL_ORDER = { 'STRONG BUY': 0, 'BUY': 1, 'NEUTRAL': 2, 'SELL': 3, 'STRONG SELL': 4 }

export default function Screener() {
  const [results, setResults] = useState([])
  const [loading, setLoading] = useState(false)
  const [progress, setProgress] = useState('')
  const [streamStatus, setStreamStatus] = useState('')
  const [actionFilter, setActionFilter] = useState('All')
  const [volumeSort, setVolumeSort] = useState('No filter')
  const [priceSort, setPriceSort] = useState('No filter')
  const [sortKey, setSortKey] = useState('combined_score')
  const [sortDir, setSortDir] = useState('desc')

  const loadCached = useCallback(async () => {
    try {
      const { results: r } = await getScreenerResults()
      if (r?.length) setResults(r)
    } catch (_) {}
  }, [])

  useEffect(() => {
    loadCached()
    const id = setInterval(loadCached, 60_000)
    return () => clearInterval(id)
  }, [loadCached])

  const runScan = async () => {
    setLoading(true)
    setProgress('Starting scan...')
    setStreamStatus('running')
    try {
      const { task_id } = await startScreener()
      const unsub = subscribeScreenerStream(task_id, (data) => {
        setProgress(data.progress || '')
        if (data.status === 'done') {
          setStreamStatus('done')
          setLoading(false)
          setResults(data.results || [])
        }
      })
      return () => unsub()
    } catch (e) {
      setLoading(false)
      setStreamStatus('')
      setProgress('')
      console.error(e)
    }
  }

  let filtered = results
  if (actionFilter === 'Buy') filtered = results.filter((r) => r.signal === 'STRONG BUY' || r.signal === 'BUY')
  else if (actionFilter === 'Short') filtered = results.filter((r) => r.signal === 'SELL' || r.signal === 'STRONG SELL')
  else if (actionFilter === 'Mixed/Unknown') filtered = results.filter((r) => r.signal === 'NEUTRAL')

  filtered = [...filtered].sort((a, b) => {
    const sgA = SIGNAL_ORDER[a.signal] ?? 2
    const sgB = SIGNAL_ORDER[b.signal] ?? 2
    if (sgA !== sgB) return sgA - sgB
    if (volumeSort === 'Lowest to highest') return (a.trade_frequency_adv || 0) - (b.trade_frequency_adv || 0)
    if (volumeSort === 'Highest to lowest') return (b.trade_frequency_adv || 0) - (a.trade_frequency_adv || 0)
    return (b.combined_score || 0) - (a.combined_score || 0)
  })
  if (priceSort === 'Lowest first') filtered.sort((a, b) => (a.last_price || 0) - (b.last_price || 0))
  if (priceSort === 'Highest first') filtered.sort((a, b) => (b.last_price || 0) - (a.last_price || 0))

  const columns = [
    { key: 'ticker', label: 'Ticker', render: (r) => <span className="font-medium">{r.ticker}</span> },
    { key: 'company_name', label: 'Company', render: (r) => (r.company_name || '').slice(0, 25) },
    { key: 'signal', label: 'Signal', render: (r) => <SignalBadge signal={r.signal} /> },
    { key: 'last_price', label: 'Price', render: (r) => (r.last_price != null ? `$${Number(r.last_price).toFixed(2)}` : '—') },
    { key: 'combined_score', label: 'Score', render: (r) => (r.combined_score != null ? Number(r.combined_score).toFixed(1) : '—') },
    { key: 'valuation_verdict', label: 'Valuation', render: (r) => r.valuation_verdict || 'N/A' },
    { key: 'sector', label: 'Sector', render: (r) => (r.sector || 'N/A').slice(0, 12) },
  ]

  return (
    <div>
      <div className="flex flex-wrap items-center gap-4 mb-4">
        <h2 className="text-2xl font-bold text-white">Screener</h2>
        <button
          type="button"
          onClick={runScan}
          disabled={loading}
          className="px-4 py-2 bg-accent text-white rounded font-medium disabled:opacity-50"
        >
          {loading ? 'Scanning...' : 'Run scan'}
        </button>
        <div className="flex gap-2">
          {['All', 'Buy', 'Short', 'Mixed/Unknown'].map((tab) => (
            <button
              key={tab}
              type="button"
              onClick={() => setActionFilter(tab)}
              className={`px-3 py-1 rounded text-sm ${actionFilter === tab ? 'bg-accent text-white' : 'bg-slate-700 text-slate-300'}`}
            >
              {tab}
            </button>
          ))}
        </div>
        <select
          value={volumeSort}
          onChange={(e) => setVolumeSort(e.target.value)}
          className="bg-slate-700 text-slate-200 rounded px-2 py-1 text-sm"
        >
          <option value="No filter">Volume: No filter</option>
          <option value="Lowest to highest">Volume: Lowest to highest</option>
          <option value="Highest to lowest">Volume: Highest to lowest</option>
        </select>
        <select
          value={priceSort}
          onChange={(e) => setPriceSort(e.target.value)}
          className="bg-slate-700 text-slate-200 rounded px-2 py-1 text-sm"
        >
          <option value="No filter">Price: No filter</option>
          <option value="Lowest first">Price: Lowest first</option>
          <option value="Highest first">Price: Highest first</option>
        </select>
      </div>
      {loading && <LoadingBar progress={progress} status={streamStatus === 'running' ? 'Scanning...' : 'Done'} />}
      <StockTable rows={filtered} columns={columns} loading={!loading && results.length === 0 && !progress} />
    </div>
  )
}
