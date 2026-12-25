import { useState } from 'react'
import type { FormEvent } from 'react'
import { apiCall } from '../../api'
import type { LivePhase, MatchProbability } from '../../api'
import { minuteText, parseMinute, PHASE_LABELS } from './liveText'

const MAX_GOALS = 10
const PHASES = Object.keys(PHASE_LABELS) as LivePhase[]

function wholeNumber(text: string, max: number): number | null {
  return /^\d{1,2}$/.test(text.trim()) && Number(text) <= max ? Number(text) : null
}

interface Props {
  m: MatchProbability
  onSaved: () => void
  onCancel: () => void
}

/** The score and minute right now. Starts from the last entry, so an update is one or two edits. */
export default function LiveScoreForm({ m, onSaved, onCancel }: Props) {
  const [home, setHome] = useState(String(m.live?.home_goals ?? 0))
  const [away, setAway] = useState(String(m.live?.away_goals ?? 0))
  const [phase, setPhase] = useState<LivePhase>(m.live?.phase ?? 'first_half')
  const [minute, setMinute] = useState(m.live ? minuteText(m.live.phase, m.live.minute) : '')
  const [added, setAdded] = useState(String(m.live?.added_time ?? 5))
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)

  async function submit(e: FormEvent) {
    e.preventDefault()
    const homeGoals = wholeNumber(home, MAX_GOALS)
    const awayGoals = wholeNumber(away, MAX_GOALS)
    if (homeGoals === null || awayGoals === null) return setError(`Goals must be whole numbers from 0 to ${MAX_GOALS}.`)
    const parsed = parseMinute(phase, minute)
    if (parsed !== null && typeof parsed === 'object') return setError(parsed.error)
    const addedTime = wholeNumber(added, 30)
    if (addedTime === null) return setError('Added time must be a whole number of minutes from 0 to 30.')

    setSaving(true)
    setError(null)
    try {
      await apiCall('PUT', `/api/matches/${m.match_id}/live-score`, {
        home_goals: homeGoals,
        away_goals: awayGoals,
        phase,
        minute: parsed,
        added_time: addedTime,
      })
      onSaved()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
      setSaving(false)
    }
  }

  const id = (name: string) => `live-${name}-${m.match_id}`
  return (
    <form className="live-form" onSubmit={submit}>
      {m.kickoff_status === 'upcoming' && (
        <p className="probability-warning">
          <span aria-hidden="true">⚠</span> This match is dated in the future. Saving a score means it has started.
        </p>
      )}
      <div className="live-fields">
        <div className="field">
          <label htmlFor={id('home')}>{m.home_team}</label>
          <input id={id('home')} inputMode="numeric" value={home} onChange={(e) => setHome(e.target.value)} />
        </div>
        <div className="field">
          <label htmlFor={id('away')}>{m.away_team}</label>
          <input id={id('away')} inputMode="numeric" value={away} onChange={(e) => setAway(e.target.value)} />
        </div>
        <div className="field">
          <label htmlFor={id('phase')}>Phase</label>
          <select id={id('phase')} value={phase} onChange={(e) => setPhase(e.target.value as LivePhase)}>
            {PHASES.map((p) => (
              <option key={p} value={p}>
                {PHASE_LABELS[p]}
              </option>
            ))}
          </select>
        </div>
        {phase !== 'half_time' && (
          <div className="field">
            <label htmlFor={id('minute')}>Minute</label>
            <input
              id={id('minute')}
              value={minute}
              placeholder={phase === 'first_half' ? '30 or 45+2' : '60 or 90+3'}
              onChange={(e) => setMinute(e.target.value)}
            />
          </div>
        )}
        <div className="field">
          <label htmlFor={id('added')}>Added time expected (2nd half)</label>
          <input id={id('added')} inputMode="numeric" value={added} onChange={(e) => setAdded(e.target.value)} />
        </div>
      </div>
      <div className="form-actions">
        <span className="spacer" />
        <button type="button" className="secondary" onClick={onCancel}>
          Cancel
        </button>
        <button type="submit" className="primary" disabled={saving}>
          {saving ? 'Saving…' : 'Save score'}
        </button>
      </div>
      {error && <p className="error">{error}</p>}
    </form>
  )
}
