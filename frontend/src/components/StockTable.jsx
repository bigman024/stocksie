import SignalBadge from './SignalBadge'

export default function StockTable({ rows, columns, sortKey, sortDir, onSort, loading }) {
  if (loading) {
    return (
      <div className="text-center py-12 text-slate-400">Loading...</div>
    )
  }
  if (!rows?.length) {
    return (
      <div className="text-center py-12 text-slate-400">No data</div>
    )
  }
  return (
    <div className="overflow-x-auto rounded-lg border border-slate-700">
      <table className="w-full text-sm">
        <thead className="bg-slate-800 text-slate-300">
          <tr>
            {columns.map(({ key, label, sortable }) => (
              <th
                key={key}
                className="px-4 py-3 text-left font-medium"
              >
                {sortable !== false ? (
                  <button
                    type="button"
                    onClick={() => onSort?.(key)}
                    className="hover:text-white flex items-center gap-1"
                  >
                    {label}
                    {sortKey === key && (sortDir === 'asc' ? ' ↑' : ' ↓')}
                  </button>
                ) : (
                  label
                )}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-700">
          {rows.map((row, i) => (
            <tr key={row.ticker || i} className="hover:bg-slate-800/50">
              {columns.map(({ key, render }) => (
                <td key={key} className="px-4 py-2">
                  {render ? render(row) : row[key]}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export { SignalBadge }
