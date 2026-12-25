import { useEffect, useState } from 'react'
import { BrowserRouter, Navigate, NavLink, Route, Routes } from 'react-router'
import { apiRequest } from './api'
import BetSlipPage from './pages/BetSlipPage'
import CalculatorPage from './pages/CalculatorPage'
import ExposurePage from './pages/ExposurePage'
import HedgePage from './pages/HedgePage'
import MarketsPage from './pages/MarketsPage'
import ModelLabPage from './pages/ModelLabPage'

type Health = 'checking' | 'ok' | 'down'

export default function App() {
  const [health, setHealth] = useState<Health>('checking')

  // Confirm the frontend can reach the backend.
  useEffect(() => {
    apiRequest<{ status: string }>('/api/health')
      .then((r) => setHealth(r.status === 'ok' ? 'ok' : 'down'))
      .catch(() => setHealth('down'))
  }, [])

  return (
    <BrowserRouter>
      <div className="app">
        <header>
          <div>
            <h1>Counterpress</h1>
            <p className="tagline">Soccer bet exposure analysis and hedge optimization</p>
          </div>
          <span className={`status ${health}`}>
            {health === 'checking' && 'Checking backend…'}
            {health === 'ok' && 'Backend connected'}
            {health === 'down' && 'Backend offline'}
          </span>
        </header>

        <nav className="tabs">
          <NavLink to="/bets">Bet Slip</NavLink>
          <NavLink to="/exposure">Exposure</NavLink>
          <NavLink to="/hedge">Hedge</NavLink>
          <NavLink to="/markets">Markets</NavLink>
          <NavLink to="/model-lab">Model Lab</NavLink>
          <NavLink to="/calculator">Calculator</NavLink>
        </nav>

        <main>
          <Routes>
            <Route path="/" element={<Navigate to="/bets" replace />} />
            <Route path="/bets" element={<BetSlipPage />} />
            <Route path="/exposure" element={<ExposurePage />} />
            <Route path="/hedge" element={<HedgePage />} />
            <Route path="/markets" element={<MarketsPage />} />
            <Route path="/model-lab" element={<ModelLabPage />} />
            <Route path="/calculator" element={<CalculatorPage />} />
            <Route path="*" element={<p className="empty">Page not found.</p>} />
          </Routes>
        </main>

        <footer>For learning and analysis. Hedging reduces risk, but it doesn't make a bet profitable.</footer>
      </div>
    </BrowserRouter>
  )
}
