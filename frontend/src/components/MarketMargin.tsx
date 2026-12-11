import { useState } from 'react'
import type { MarketResponse, OddsInputValue } from '../api'
import { percent } from '../format'
import { useApi } from '../useApi'
import OddsInput from './OddsInput'

interface Outcome {
  id: string
  name: string
  odds: OddsInputValue
}

const newOutcome = (name: string, value = ''): Outcome => ({
  id: crypto.randomUUID(),
  name,
  odds: { value, format: 'american' },
})

export default function MarketMargin() {
  // Default: a 1X2 market (home / draw / away).
  const [outcomes, setOutcomes] = useState<Outcome[]>([
    newOutcome('Home', '+150'),
    newOutcome('Draw', '+230'),
    newOutcome('Away', '+190'),
  ])

  const complete = outcomes.every((o) => o.odds.value.trim() !== '')
  const { data, error } = useApi<MarketResponse>(
    '/api/odds/market',
    complete ? { outcomes: outcomes.map((o) => o.odds) } : null,
  )

  const update = (id: string, odds: OddsInputValue) =>
    setOutcomes((list) => list.map((o) => (o.id === id ? { ...o, odds } : o)))
  const remove = (id: string) => setOutcomes((list) => list.filter((o) => o.id !== id))
  const add = () => setOutcomes((list) => [...list, newOutcome(`Outcome ${list.length + 1}`)])

  return (
    <section className="card">
      <h2>Market margin (vig)</h2>
      <p className="hint">
        Enter <strong>every</strong> outcome of one market from the same bookmaker to see its margin and the fair
        (no-vig) price of each outcome.
      </p>

      {outcomes.map((o) => (
        <div className="row" key={o.id}>
          <OddsInput label={o.name} value={o.odds} onChange={(odds) => update(o.id, odds)} />
          <button
            type="button"
            className="icon-button"
            aria-label={`Remove ${o.name}`}
            disabled={outcomes.length <= 2}
            onClick={() => remove(o.id)}
          >
            ×
          </button>
        </div>
      ))}
      <button type="button" className="secondary" onClick={add}>
        + Add outcome
      </button>

      {error && <p className="error">{error}</p>}
      {data && !error && data.outcomes.length === outcomes.length && (
        <>
          <p className="headline">
            Bookmaker margin: <strong>{percent(data.overround)}</strong>
          </p>
          <table>
            <thead>
              <tr>
                <th>Outcome</th>
                <th>Price</th>
                <th>Implied</th>
                <th>Fair prob.</th>
                <th>Fair price</th>
              </tr>
            </thead>
            <tbody>
              {outcomes.map((o, i) => (
                <tr key={o.id}>
                  <td>{o.name}</td>
                  <td>{data.outcomes[i].decimal.toFixed(3)}</td>
                  <td>{percent(data.outcomes[i].implied_probability, 1)}</td>
                  <td>{percent(data.fair_probabilities[i], 1)}</td>
                  <td>{data.fair_decimal_odds[i].toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="footnote">
            The fair prices remove the margin proportionally. That's the simplest method, and it ignores that
            bookmakers usually load more margin onto longshots.
          </p>
        </>
      )}
    </section>
  )
}
