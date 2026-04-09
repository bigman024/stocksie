import { Routes, Route } from 'react-router-dom'
import Layout from './components/Layout'
import Screener from './pages/Screener'
import Dashboard from './pages/Dashboard'
import MarketSectors from './pages/MarketSectors'
import Alerts from './pages/Alerts'
import InsiderIntel from './pages/InsiderIntel'
import ModelResults from './pages/ModelResults'
import Valuation from './pages/Valuation'
import News from './pages/News'
import IndustrySearch from './pages/IndustrySearch'

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<Layout />}>
        <Route index element={<Screener />} />
        <Route path="dashboard" element={<Dashboard />} />
        <Route path="market" element={<MarketSectors />} />
        <Route path="alerts" element={<Alerts />} />
        <Route path="news" element={<News />} />
        <Route path="insider" element={<InsiderIntel />} />
        <Route path="model" element={<ModelResults />} />
        <Route path="valuation" element={<Valuation />} />
        <Route path="industries" element={<IndustrySearch />} />
      </Route>
    </Routes>
  )
}
