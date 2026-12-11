import { useEffect, useState } from 'react'
import { apiRequest } from './api'
import HedgeCalculator from './components/HedgeCalculator'
import MarketMargin from './components/MarketMargin'
import OddsConverter from './components/OddsConverter'

type Health = 'checking' | 'ok' | 'down'

export default function App() {
  const [health, setHealth] = useState<Health>('checking')

  // Milestone 1 "hello": confirm the frontend can reach the backend.
  useEffect(() => {
    apiRequest<{ status: string }>('/api/health')
      .then((r) => setHealth(r.status === 'ok' ? 'ok' : 'down'))
      .catch(() => setHealth('down'))
  }, [])

  return (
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

      <main>
        <HedgeCalculator />
        <OddsConverter />
        <MarketMargin />
      </main>

      <footer>For learning and analysis. Hedging reduces risk, but it doesn't make a bet profitable.</footer>
    </div>
  )
}
