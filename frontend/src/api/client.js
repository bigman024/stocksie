/**
 * API client for Stock Predictor backend.
 * Base URL: VITE_API_URL (empty in dev = same origin, proxy /api to backend).
 * In production (e.g. Netlify), set VITE_API_URL to your Render backend URL at build time.
 */

const baseUrl = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')

function url(path) {
  return path.startsWith('http') ? path : `${baseUrl}${path.startsWith('/') ? path : '/' + path}`
}

const BACKEND_MISCONFIG_MSG = 'Backend not reached (got HTML). In Netlify, set VITE_API_URL to your Render API URL (e.g. https://your-app.onrender.com), then redeploy.'

/**
 * Demo mode (VITE_DEMO=true): serve saved real API responses bundled in src/demo/
 * instead of calling the backend. Used for the static showcase on Netlify.
 */
export const IS_DEMO = import.meta.env.VITE_DEMO === 'true'
export const DEMO_TICKERS = ['AAPL', 'NVDA', 'MSFT', 'TSLA', 'AMZN']
const demoFiles = import.meta.glob('../demo/*.json')

async function demoGet(path) {
  const [p] = path.split('?')
  const parts = p.replace(/^\/api\//, '').split('/')
  let key
  if (parts[0] === 'screener') key = 'screener_results'
  else if (parts[0] === 'industry-search') key = 'industry_semiconductors'
  else if (parts.length > 1) {
    const t = decodeURIComponent(parts[1]).toUpperCase()
    if (!DEMO_TICKERS.includes(t)) {
      throw new Error(`This is a demo with saved data. Try one of: ${DEMO_TICKERS.join(', ')}.`)
    }
    key = `${parts[0]}_${t}`
  } else key = parts[0]
  const load = demoFiles[`../demo/${key}.json`]
  if (!load) throw new Error('This feature needs the live backend and is not part of the demo.')
  await new Promise((r) => setTimeout(r, 350))
  return (await load()).default
}

export async function apiGet(path) {
  if (IS_DEMO) return demoGet(path)
  const res = await fetch(url(path))
  const text = await res.text()
  if (!res.ok) {
    let detail = text
    try {
      const j = JSON.parse(text)
      detail = j.detail || j.message || text
    } catch (_) {}
    throw new Error(detail)
  }
  if (text.trimStart().startsWith('<')) {
    throw new Error(BACKEND_MISCONFIG_MSG)
  }
  try {
    return JSON.parse(text)
  } catch (_) {
    throw new Error(BACKEND_MISCONFIG_MSG)
  }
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
  if (IS_DEMO) {
    let cancelled = false
    onEvent({ status: 'running', progress: 'Scanning saved universe (demo)...' })
    setTimeout(async () => {
      if (cancelled) return
      const { results } = await demoGet('/api/screener/results')
      if (!cancelled) onEvent({ status: 'done', progress: '', results })
    }, 1500)
    return () => { cancelled = true }
  }
  const u = url(`/api/screener/stream/${taskId}`)
  const es = new EventSource(u)
  es.onmessage = (e) => {
    try {
      const raw = typeof e.data === 'string' ? e.data : ''
      if (!raw || raw.trimStart().startsWith('<')) {
        onEvent({ error: BACKEND_MISCONFIG_MSG, status: 'done' })
        es.close()
        return
      }
      const data = JSON.parse(raw)
      onEvent(data)
      if (data.status === 'done') es.close()
    } catch (err) {
      onEvent({ error: BACKEND_MISCONFIG_MSG, status: 'done' })
      es.close()
    }
  }
  es.onerror = () => {
    onEvent({ error: 'Stream connection failed. Check VITE_API_URL points to your backend.', status: 'done' })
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

export async function industrySearch(q) {
  return apiGet(`/api/industry-search?q=${encodeURIComponent(q || '')}`)
}

export async function getRelationships(ticker) {
  return apiGet(`/api/relationships/${encodeURIComponent(ticker)}`)
}
