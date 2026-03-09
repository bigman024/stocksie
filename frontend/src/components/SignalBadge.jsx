const styles = {
  'STRONG BUY': 'bg-green-600 text-white',
  'BUY': 'bg-green-500/90 text-white',
  'NEUTRAL': 'bg-slate-500 text-white',
  'SELL': 'bg-red-500/90 text-white',
  'STRONG SELL': 'bg-red-600 text-white',
}

export default function SignalBadge({ signal }) {
  const s = (signal || 'NEUTRAL').trim()
  const label = s === 'NEUTRAL' ? 'Mixed signals' : s
  const cls = styles[s] || styles['NEUTRAL']
  return (
    <span className={`inline-block px-2 py-0.5 rounded text-xs font-medium ${cls}`}>
      {label}
    </span>
  )
}
