export default function LoadingBar({ progress, status = 'Loading...' }) {
  return (
    <div className="rounded-lg bg-slate-700 p-4">
      <p className="text-sm text-slate-300 mb-2">{status}</p>
      {progress && <p className="text-sm font-medium text-accent">{progress}</p>}
      <div className="mt-2 h-2 bg-slate-600 rounded overflow-hidden">
        <div
          className="h-full bg-accent transition-all duration-300"
          style={{ width: status === 'Done' ? '100%' : '30%' }}
        />
      </div>
    </div>
  )
}
