import { useState } from 'react'
import { apiCall } from '../../api'
import type { Bet, Leg, YesNo } from '../../api'
import { money, signedMoney } from '../../format'
import { describeLeg, RESULT_LABELS } from '../../legs'

interface Props {
  bet: Bet
  onEdit: () => void
  onChanged: () => void
}

function statusOf(bet: Bet): { label: string; tone: string } {
  if (bet.status === 'open' || bet.payout === null || bet.profit === null) return { label: 'Open', tone: 'open' }
  if (bet.profit > 0) return { label: 'Won', tone: 'win' }
  if (bet.payout === 0) return { label: 'Lost', tone: 'lose' }
  if (bet.profit === 0) return { label: 'Push', tone: 'push' }
  return { label: 'Partly lost', tone: 'lose' }
}

export default function BetCard({ bet, onEdit, onChanged }: Props) {
  const [confirmDelete, setConfirmDelete] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const status = statusOf(bet)
  const isParlay = bet.legs.length > 1

  async function run(action: () => Promise<unknown>) {
    setError(null)
    try {
      await action()
      onChanged()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  const setCustom = (leg: Leg, result: YesNo | null) =>
    run(() => apiCall('PUT', `/api/legs/${leg.id}/custom-result`, { result }))

  return (
    <article className="bet-card">
      <header>
        <div>
          <strong>{isParlay ? `${bet.legs.length}-leg parlay` : 'Single'}</strong>
          <span className="muted">
            {' '}
            · #{bet.id}
            {bet.bookmaker && ` · ${bet.bookmaker}`}
          </span>
        </div>
        <span className={`badge ${status.tone}`}>{status.label}</span>
      </header>

      <ul className="legs">
        {bet.legs.map((leg) => (
          <li key={leg.id}>
            <div className="leg-main">
              <span className="muted">{leg.match_label}</span>
              <span>{describeLeg(leg)}</span>
            </div>
            <span className="leg-odds">
              {leg.odds_input}
              {leg.odds_format !== 'decimal' && <span className="muted"> ({leg.odds_decimal.toFixed(2)})</span>}
            </span>
            {leg.market === 'custom' && (
              <span className="custom-buttons" role="group" aria-label="Did it happen?">
                {(['yes', 'no'] as const).map((r) => (
                  <button
                    key={r}
                    type="button"
                    className={leg.custom_result === r ? 'chip active' : 'chip'}
                    aria-pressed={leg.custom_result === r}
                    onClick={() => setCustom(leg, leg.custom_result === r ? null : r)}
                  >
                    {r === 'yes' ? 'Happened' : "Didn't"}
                  </button>
                ))}
              </span>
            )}
            <span className={`badge small ${leg.result ?? 'open'}`}>{leg.result ? RESULT_LABELS[leg.result] : 'Open'}</span>
          </li>
        ))}
      </ul>

      <footer>
        <dl className="bet-numbers">
          <div><dt>Stake</dt><dd>{money(bet.stake)}</dd></div>
          <div><dt>Odds</dt><dd>{bet.combined_odds.toFixed(2)}</dd></div>
          {bet.profit === null ? (
            <div><dt>Returns if it wins</dt><dd>{money(bet.potential_return)}</dd></div>
          ) : (
            <div>
              <dt>Result</dt>
              <dd className={bet.profit > 0 ? 'positive' : bet.profit < 0 ? 'negative' : ''}>{signedMoney(bet.profit)}</dd>
            </div>
          )}
        </dl>
        <div className="card-actions">
          <button type="button" className="link" onClick={onEdit}>
            Edit
          </button>
          {confirmDelete ? (
            <>
              <button type="button" className="link danger" onClick={() => run(() => apiCall('DELETE', `/api/bets/${bet.id}`))}>
                Confirm delete
              </button>
              <button type="button" className="link" onClick={() => setConfirmDelete(false)}>
                Keep
              </button>
            </>
          ) : (
            <button type="button" className="link" onClick={() => setConfirmDelete(true)}>
              Delete
            </button>
          )}
        </div>
      </footer>
      {bet.note && <p className="bet-note">{bet.note}</p>}
      {error && <p className="error">{error}</p>}
    </article>
  )
}
