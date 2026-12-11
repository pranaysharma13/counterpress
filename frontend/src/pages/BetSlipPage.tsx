import { useState } from 'react'
import type { Bet, Match } from '../api'
import BetCard from '../components/betslip/BetCard'
import BetForm from '../components/betslip/BetForm'
import MatchesPanel from '../components/betslip/MatchesPanel'
import { money, signedMoney } from '../format'
import { useResource } from '../useResource'

export default function BetSlipPage() {
  const matches = useResource<Match[]>('/api/matches')
  const bets = useResource<Bet[]>('/api/bets')
  const [editing, setEditing] = useState<Bet | null>(null)
  const [formVersion, setFormVersion] = useState(0)

  // Scores settle bets, and bets change match leg counts, so refresh both after any change.
  const refresh = () => {
    matches.reload()
    bets.reload()
  }

  function afterSave() {
    setEditing(null)
    setFormVersion((v) => v + 1) // remounts the form, which clears it
    refresh()
  }

  function startEdit(bet: Bet) {
    setEditing(bet)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  const allBets = bets.data ?? []
  const open = allBets.filter((b) => b.status === 'open')
  const settled = allBets.filter((b) => b.status === 'settled')
  const openStake = open.reduce((sum, b) => sum + b.stake, 0)
  const settledProfit = settled.reduce((sum, b) => sum + (b.profit ?? 0), 0)

  return (
    <>
      {(matches.error || bets.error) && <p className="error banner">{matches.error ?? bets.error}</p>}

      <div className="page-grid">
        <MatchesPanel matches={matches.data ?? []} onChanged={refresh} />
        {matches.data && (
          <BetForm
            // A new key gives a fresh, empty form (or a form loaded with the bet being edited).
            key={editing ? `edit-${editing.id}` : `new-${formVersion}`}
            matches={matches.data}
            editing={editing}
            onSaved={afterSave}
            onCancel={() => setEditing(null)}
          />
        )}
      </div>

      <section className="bets-section">
        <div className="section-header">
          <h2>Open bets ({open.length})</h2>
          <span className="muted">{money(openStake)} staked</span>
        </div>
        {open.length === 0 ? (
          <p className="empty">No open bets.</p>
        ) : (
          <div className="bet-grid">
            {open.map((b) => (
              <BetCard key={b.id} bet={b} onEdit={() => startEdit(b)} onChanged={refresh} />
            ))}
          </div>
        )}
      </section>

      {settled.length > 0 && (
        <section className="bets-section">
          <div className="section-header">
            <h2>Settled ({settled.length})</h2>
            <span className={settledProfit >= 0 ? 'positive' : 'negative'}>{signedMoney(Math.round(settledProfit * 100) / 100)}</span>
          </div>
          <div className="bet-grid">
            {settled.map((b) => (
              <BetCard key={b.id} bet={b} onEdit={() => startEdit(b)} onChanged={refresh} />
            ))}
          </div>
        </section>
      )}
    </>
  )
}
