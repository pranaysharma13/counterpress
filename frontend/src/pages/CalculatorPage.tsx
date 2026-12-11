import HedgeCalculator from '../components/HedgeCalculator'
import MarketMargin from '../components/MarketMargin'
import OddsConverter from '../components/OddsConverter'

export default function CalculatorPage() {
  return (
    <div className="page-grid">
      <HedgeCalculator />
      <OddsConverter />
      <MarketMargin />
    </div>
  )
}
