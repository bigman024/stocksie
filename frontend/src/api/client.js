/**
 * API client for Stock Predictor backend.
 * Base URL: VITE_API_URL (empty in dev = same origin, proxy /api to backend).
 */

const baseUrl = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')

function url(path) {
  return path.startsWith('http') ? path : `${baseUrl}${path.startsWith('/') ? path : '/' + path}`
}

export async function apiGet(path) {
  const res = await fetch(url(path))
  if (!res.ok) {
    const text = await res.text()
    let detail = text
    try {
      const j = JSON.parse(text)
      detail = j.detail || j.message || text
    } catch (_) {}
    throw new Error(detail)
  }
  return res.json()
}

export async function startScreener() {
  return apiGet('/api/screener/start')
}

export async function getScreenerResults() {
  return apiGet('/api/screener/results')
}

/**
 * Subscribe to screener progress/results via SSE.
 * @param {string} taskId
 * @param {(data: { status: string, progress?: string, results?: any[] }) => void} onEvent
 * @returns {() => void} unsubscribe
 */
export function subscribeScreenerStream(taskId, onEvent) {
  const u = url(`/api/screener/stream/${taskId}`)
  const es = new EventSource(u)
  es.onmessage = (e) => {
    try {
      const data = JSON.parse(e.data)
      onEvent(data)
      if (data.status === 'done') es.close()
    } catch (err) {
      console.warn('SSE parse error', err)
    }
  }
  es.onerror = () => {
    es.close()
  }
  return () => es.close()
}

export async function getDashboard(ticker) {
  return apiGet(`/api/dashboard/${encodeURIComponent(ticker)}`)
}

export async function getMarket() {
  return apiGet('/api/market')
}

export async function getAlerts() {
  return apiGet('/api/alerts')
}

export async function getInsider(ticker) {
  return apiGet(`/api/insider/${encodeURIComponent(ticker)}`)
}

export async function getValuation(ticker) {
  return apiGet(`/api/valuation/${encodeURIComponent(ticker)}`)
}

export async function getModelResults(ticker) {
  return apiGet(`/api/model/${encodeURIComponent(ticker)}`)
}

export async function getNews() {
  return apiGet('/api/news')
}
