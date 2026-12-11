import { useState } from 'react'
import type { FormEvent } from 'react'
import { apiCall } from '../../api'
import type { Bet, BetIn, LegIn, Match } from '../../api'
import { MARKET_DEFAULTS, MARKETS_WITH_LINE } from '../../legs'
import LegEditor from './LegEditor'
import type { LegDraft } from './LegEditor'

interface Props {
  matches: Match[]
  editing: Bet | null // null = adding a new bet
  onSaved: () => void
  onCancel: () => void
}

function newLeg(matchId: string): LegDraft {
  return {
    key: crypto.randomUUID(),
    matchId,
    market: 'match_result',
    ...MARKET_DEFAULTS.match_result,
    description: '',
    odds: { value: '', format: 'american' },
  }
}

function legFromBet(leg: Bet['legs'][number]): LegDraft {
  return {
    key: crypto.randomUUID(),
    matchId: String(leg.match_id),
    market: leg.market,
    selection: leg.selection,
    line: leg.line?.toString() ?? '',
    description: leg.description ?? '',
    odds: { value: leg.odds_input, format: leg.odds_format },
  }
}

/** Turn the typed drafts into the request body, or return an error message. */
function toBetIn(stakeText: string, bookmaker: string, note: string, legs: LegDraft[]): BetIn | string {
  const stake = Number(stakeText)
  if (stakeText.trim() === '' || !Number.isFinite(stake) || stake <= 0) return 'Stake must be a number above 0.'

  const legsIn: LegIn[] = []
  for (const [i, d] of legs.entries()) {
    const prefix = legs.length > 1 ? `Leg ${i + 1}: ` : ''
    if (!d.matchId) return `${prefix}pick a match.`
    if (!d.odds.value.trim()) return `${prefix}enter the odds.`

    let line: number | null = null
    if (MARKETS_WITH_LINE.includes(d.market)) {
      line = Number(d.line)
      if (d.line.trim() === '' || !Number.isFinite(line)) return `${prefix}the line must be a number (e.g. 2.5).`
    }
    legsIn.push({
      match_id: Number(d.matchId),
      market: d.market,
      selection: d.selection,
      line,
      description: d.market === 'custom' ? d.description : null,
      odds: d.odds,
    })
  }
  return { stake, bookmaker: bookmaker || null, note: note || null, legs: legsIn }
}

export default function BetForm({ matches, editing, onSaved, onCancel }: Props) {
  const firstMatch = matches[0] ? String(matches[0].id) : ''
  const [stakeText, setStakeText] = useState(editing ? String(editing.stake) : '10')
  const [bookmaker, setBookmaker] = useState(editing?.bookmaker ?? '')
  const [note, setNote] = useState(editing?.note ?? '')
  const [legs, setLegs] = useState<LegDraft[]>(() => (editing ? editing.legs.map(legFromBet) : [newLeg(firstMatch)]))
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)

  // A leg can point at a match that isn't in the list (e.g. the form opened before any match
  // existed). Fall back to the first match, so the dropdown and the saved bet always agree.
  const resolvedLegs = legs.map((l) => (matches.some((m) => String(m.id) === l.matchId) ? l : { ...l, matchId: firstMatch }))

  if (matches.length === 0) {
    return (
      <section className="card">
        <h2>Add a bet</h2>
        <p className="empty">Add a match first. Every leg belongs to a match.</p>
      </section>
    )
  }

  const updateLeg = (key: string, draft: LegDraft) => setLegs((list) => list.map((l) => (l.key === key ? draft : l)))
  const removeLeg = (key: string) => setLegs((list) => list.filter((l) => l.key !== key))
  const addLeg = () => setLegs((list) => [...list, newLeg(resolvedLegs.at(-1)?.matchId ?? firstMatch)])

  async function submit(e: FormEvent) {
    e.preventDefault()
    const body = toBetIn(stakeText, bookmaker, note, resolvedLegs)
    if (typeof body === 'string') {
      setError(body)
      return
    }
    setError(null)
    setSaving(true)
    try {
      if (editing) {
        await apiCall('PUT', `/api/bets/${editing.id}`, body)
      } else {
        await apiCall('POST', '/api/bets', body)
      }
      onSaved()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setSaving(false)
    }
  }

  return (
    <section className="card">
      <h2>{editing ? `Edit bet #${editing.id}` : 'Add a bet'}</h2>
      <p className="hint">One leg is a single bet. Add more legs to make a parlay; its odds are the legs' odds multiplied.</p>

      <form onSubmit={submit}>
        <div className="grid-3">
          <div className="field">
            <label htmlFor="bet-stake">Stake ($)</label>
            <input id="bet-stake" inputMode="decimal" value={stakeText} onChange={(e) => setStakeText(e.target.value)} />
          </div>
          <div className="field">
            <label htmlFor="bet-book">Bookmaker (optional)</label>
            <input id="bet-book" maxLength={60} value={bookmaker} onChange={(e) => setBookmaker(e.target.value)} />
          </div>
          <div className="field">
            <label htmlFor="bet-note">Note (optional)</label>
            <input id="bet-note" maxLength={300} value={note} onChange={(e) => setNote(e.target.value)} />
          </div>
        </div>

        {resolvedLegs.map((leg, i) => (
          <LegEditor
            key={leg.key}
            index={i}
            draft={leg}
            matches={matches}
            canRemove={legs.length > 1}
            onChange={(d) => updateLeg(leg.key, d)}
            onRemove={() => removeLeg(leg.key)}
          />
        ))}

        <div className="form-actions">
          <button type="button" className="secondary" onClick={addLeg} disabled={legs.length >= 20}>
            + Add leg
          </button>
          <span className="spacer" />
          {editing && (
            <button type="button" className="secondary" onClick={onCancel}>
              Cancel
            </button>
          )}
          <button type="submit" className="primary" disabled={saving}>
            {editing ? 'Save changes' : legs.length > 1 ? `Add ${legs.length}-leg parlay` : 'Add bet'}
          </button>
        </div>
        {error && <p className="error">{error}</p>}
      </form>
    </section>
  )
}
