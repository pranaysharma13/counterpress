import { useState } from 'react'
import type { HedgeResponse, HedgeView, OddsInputValue } from '../api'
import { money, signedMoney } from '../format'
import { useApi } from '../useApi'
import OddsInput from './OddsInput'

function toNumber(text: string): number | null {
  if (text.trim() === '') return null
  const n = Number(text)
  return Number.isFinite(n) ? n : null
}

function profitClass(n: number): string {
  if (n > 0) return 'positive'
  if (n < 0) return 'negative'
  return ''
}

function ResultCells({ view }: { view: HedgeView }) {
  return (
    <>
      <td>{money(view.hedge_stake)}</td>
      <td className={profitClass(view.profit_if_original_wins)}>{signedMoney(view.profit_if_original_wins)}</td>
      <td className={profitClass(view.profit_if_hedge_wins)}>{signedMoney(view.profit_if_hedge_wins)}</td>
    </>
  )
}

export default function HedgeCalculator() {
  // Defaults: the $10 parlay at +900 example from our planning.
  const [stakeText, setStakeText] = useState('10')
  const [original, setOriginal] = useState<OddsInputValue>({ value: '+900', format: 'american' })
  const [hedgeOdds, setHedgeOdds] = useState<OddsInputValue>({ value: '-110', format: 'american' })
  const [percentHedged, setPercentHedged] = useState(50)
  const [floorText, setFloorText] = useState('')

  const stake = toNumber(stakeText)
  const floor = toNumber(floorText)
  const stakeError = stakeText.trim() !== '' && (stake === null || stake <= 0) ? 'Stake must be a number above 0.' : null
  const floorError = floorText.trim() !== '' && floor === null ? 'Floor must be a number (e.g. -5 or 20).' : null

  const ready = stake !== null && stake > 0 && original.value.trim() !== '' && hedgeOdds.value.trim() !== ''
  const base = ready ? { stake, original_odds: original, hedge_odds: hedgeOdds } : null

  // Two separate requests, so an impossible floor doesn't hide the main results.
  const main = useApi<HedgeResponse>('/api/hedge', base ? { ...base, fraction: percentHedged / 100 } : null)
  const floorResult = useApi<HedgeResponse>('/api/hedge', base && floor !== null && !floorError ? { ...base, floor } : null)

  const data = main.data

  return (
    <section className="card wide">
      <h2>Hedge calculator</h2>
      <p className="hint">
        You've already placed the <strong>original bet</strong>. For a parlay, enter its combined odds. The hedge is a
        bet on the opposite outcome. Profits count everything you've staked.
      </p>

      <div className="grid-3">
        <div className="field">
          <label htmlFor="stake">Original stake ($)</label>
          <input id="stake" inputMode="decimal" value={stakeText} onChange={(e) => setStakeText(e.target.value)} />
        </div>
        <OddsInput label="Original odds" value={original} onChange={setOriginal} />
        <OddsInput label="Hedge odds (opposite side)" value={hedgeOdds} onChange={setHedgeOdds} />
      </div>
      {stakeError && <p className="error">{stakeError}</p>}

      <div className="field">
        <label htmlFor="fraction">
          Partial hedge: <strong>{percentHedged}%</strong> of a full hedge
        </label>
        <input
          id="fraction"
          type="range"
          min={0}
          max={100}
          step={5}
          value={percentHedged}
          onChange={(e) => setPercentHedged(Number(e.target.value))}
        />
      </div>

      {main.error && <p className="error">{main.error}</p>}
      {data && !main.error && data.partial && (
        <>
          <table>
            <thead>
              <tr>
                <th></th>
                <th>Hedge stake</th>
                <th>If original wins</th>
                <th>If hedge wins</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row">Partial ({percentHedged}%)</th>
                <ResultCells view={data.partial} />
              </tr>
              <tr>
                <th scope="row">Full hedge</th>
                <ResultCells view={data.full} />
              </tr>
            </tbody>
          </table>

          {data.full.worst_case > 0 && (
            <p className="note good">
              A full hedge locks in <strong>{money(data.full.worst_case)}</strong> whichever side wins.
            </p>
          )}
          {data.full.worst_case < 0 && (
            <p className="note bad">
              At these prices, a full hedge locks in a <strong>loss of {money(-data.full.worst_case)}</strong>. Hedging
              here buys certainty, not profit.
            </p>
          )}
        </>
      )}

      <div className="field narrow">
        <label htmlFor="floor">Or: guarantee at least ($)</label>
        <input
          id="floor"
          inputMode="decimal"
          placeholder="e.g. -5 = lose at most $5"
          value={floorText}
          onChange={(e) => setFloorText(e.target.value)}
        />
      </div>
      {floorError && <p className="error">{floorError}</p>}
      {floorResult.error && <p className="error">{floorResult.error}</p>}
      {floorResult.data?.for_floor && !floorResult.error && floor !== null && (
        <p className="note">
          Bet <strong>{money(floorResult.data.for_floor.hedge_stake)}</strong> on the hedge. If the original wins:{' '}
          <strong>{signedMoney(floorResult.data.for_floor.profit_if_original_wins)}</strong>. If the hedge wins:{' '}
          <strong>{signedMoney(floorResult.data.for_floor.profit_if_hedge_wins)}</strong>.
        </p>
      )}
    </section>
  )
}
