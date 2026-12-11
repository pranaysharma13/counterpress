import { useState } from 'react'
import type { FormEvent } from 'react'
import { apiCall } from '../../api'
import type { Match } from '../../api'

interface Props {
  matches: Match[]
  onChanged: () => void
}

const today = () => new Date().toLocaleDateString('en-CA') // YYYY-MM-DD in your local time zone

export default function MatchesPanel({ matches, onChanged }: Props) {
  const [home, setHome] = useState('')
  const [away, setAway] = useState('')
  const [day, setDay] = useState(today)
  const [error, setError] = useState<string | null>(null)

  async function addMatch(e: FormEvent) {
    e.preventDefault()
    setError(null)
    try {
      await apiCall('POST', '/api/matches', { home_team: home, away_team: away, match_date: day })
      setHome('')
      setAway('')
      onChanged()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  return (
    <section className="card">
      <h2>Matches</h2>
      <p className="hint">Add the matches you're betting on. Enter the final score to settle their bets.</p>

      <form className="match-form" onSubmit={addMatch}>
        <input aria-label="Home team" placeholder="Home" value={home} onChange={(e) => setHome(e.target.value)} />
        <span className="vs">vs</span>
        <input aria-label="Away team" placeholder="Away" value={away} onChange={(e) => setAway(e.target.value)} />
        <input aria-label="Match date" type="date" value={day} onChange={(e) => setDay(e.target.value)} />
        <button type="submit" className="primary" disabled={!home.trim() || !away.trim() || !day}>
          Add
        </button>
      </form>
      {error && <p className="error">{error}</p>}

      {matches.length === 0 ? (
        <p className="empty">No matches yet.</p>
      ) : (
        <ul className="match-list">
          {matches.map((m) => (
            // The key includes the score so the row's inputs reset when the saved score changes.
            <MatchRow key={`${m.id}-${m.home_goals}-${m.away_goals}`} match={m} onChanged={onChanged} />
          ))}
        </ul>
      )}
    </section>
  )
}

function MatchRow({ match, onChanged }: { match: Match; onChanged: () => void }) {
  const [homeGoals, setHomeGoals] = useState(match.home_goals?.toString() ?? '')
  const [awayGoals, setAwayGoals] = useState(match.away_goals?.toString() ?? '')
  const [error, setError] = useState<string | null>(null)

  const played = match.home_goals !== null
  const changed = homeGoals !== (match.home_goals?.toString() ?? '') || awayGoals !== (match.away_goals?.toString() ?? '')

  async function run(action: () => Promise<unknown>) {
    setError(null)
    try {
      await action()
      onChanged()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  const saveScore = () =>
    run(() =>
      apiCall('PUT', `/api/matches/${match.id}/score`, {
        home_goals: homeGoals === '' ? null : Number(homeGoals),
        away_goals: awayGoals === '' ? null : Number(awayGoals),
      }),
    )
  const clearScore = () =>
    run(() => apiCall('PUT', `/api/matches/${match.id}/score`, { home_goals: null, away_goals: null }))
  const remove = () => run(() => apiCall('DELETE', `/api/matches/${match.id}`))

  return (
    <li className="match-row">
      <div className="match-info">
        <strong>{match.label}</strong>
        <span className="muted">
          {match.match_date} · {match.leg_count} {match.leg_count === 1 ? 'leg' : 'legs'}
          {played && ' · final'}
        </span>
      </div>
      <div className="score-inputs">
        <input
          aria-label={`${match.home_team} goals`}
          type="number"
          min={0}
          max={99}
          value={homeGoals}
          onChange={(e) => setHomeGoals(e.target.value)}
        />
        <span>–</span>
        <input
          aria-label={`${match.away_team} goals`}
          type="number"
          min={0}
          max={99}
          value={awayGoals}
          onChange={(e) => setAwayGoals(e.target.value)}
        />
        <button type="button" className="secondary" disabled={!changed} onClick={saveScore}>
          Save score
        </button>
        {played && (
          <button type="button" className="link" onClick={clearScore}>
            Clear
          </button>
        )}
        <button
          type="button"
          className="icon-button"
          aria-label={`Delete ${match.label}`}
          title={match.leg_count > 0 ? 'Delete its bets first' : 'Delete match'}
          disabled={match.leg_count > 0}
          onClick={remove}
        >
          ×
        </button>
      </div>
      {error && <p className="error">{error}</p>}
    </li>
  )
}
