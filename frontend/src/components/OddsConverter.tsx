import { useState } from 'react'
import type { OddsInputValue, OddsView } from '../api'
import { percent } from '../format'
import { useApi } from '../useApi'
import OddsInput from './OddsInput'

export default function OddsConverter() {
  const [odds, setOdds] = useState<OddsInputValue>({ value: '-110', format: 'american' })
  const { data, error } = useApi<OddsView>('/api/odds/convert', odds.value.trim() ? odds : null)

  return (
    <section className="card">
      <h2>Odds converter</h2>
      <p className="hint">Type a price in any format to see it in the others, plus the probability it implies.</p>

      <OddsInput label="Odds" value={odds} onChange={setOdds} />

      {error && <p className="error">{error}</p>}
      {data && !error && (
        <dl className="stats">
          <div><dt>Decimal</dt><dd>{data.decimal.toFixed(3)}</dd></div>
          <div><dt>American</dt><dd>{data.american}</dd></div>
          <div><dt>Fractional</dt><dd>≈ {data.fractional}</dd></div>
          <div><dt>Implied probability</dt><dd>{percent(data.implied_probability)}</dd></div>
        </dl>
      )}
      <p className="footnote">The implied probability still includes the bookmaker's margin.</p>
    </section>
  )
}
