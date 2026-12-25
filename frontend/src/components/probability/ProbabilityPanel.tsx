import { useState } from 'react'
import { apiCall } from '../../api'
import type { EventProbability, GoalModels, MatchProbability, ProbabilityBlock, SourceChoice } from '../../api'
import { useResource } from '../../useResource'
import { shortDate } from '../markets/marketsText'
import { CHOICE_LABELS, day, describeSource, missingLines } from './probabilityText'
import TeamPicker from './TeamPicker'

interface Props {
  block: ProbabilityBlock
  onChanged: () => void // a source, mapping, estimate or model changed: load the numbers again
}

/** Where each probability comes from, and how to change it. Shared by Exposure and Hedge. */
export default function ProbabilityPanel({ block, onChanged }: Props) {
  const models = useResource<GoalModels>('/api/goal-models')
  const [refitting, setRefitting] = useState(false)
  const [refitError, setRefitError] = useState<string | null>(null)

  async function refit() {
    setRefitting(true)
    setRefitError(null)
    try {
      await apiCall<GoalModels>('POST', '/api/goal-models/refit')
      models.reload()
      onChanged()
    } catch (err) {
      setRefitError(err instanceof Error ? err.message : String(err))
    } finally {
      setRefitting(false)
    }
  }

  const leagueName = (code: string) => models.data?.models.find((m) => m.league === code)?.name ?? code
  const fitted = models.data?.models ?? []

  return (
    <section className="card wide probability-panel">
      <h2>Pre-match probabilities</h2>
      <p className="hint">
        How likely each final score is, from Pinnacle&apos;s odds or from a goals model. Both describe a match before
        kick-off, so they stop counting once it starts. Matches and custom events are treated as independent of each
        other, which is a simplification, above all for an event on the same match.
      </p>

      {!block.available && (
        <div className="note bad">
          <strong>Probability numbers are hidden</strong> until every match has a source:
          <ul>
            {missingLines(block).map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
        </div>
      )}

      <ul className="probability-list">
        {block.matches.map((m) => (
          <MatchRow key={m.match_id} m={m} models={models.data} leagueName={leagueName} onChanged={onChanged} />
        ))}
        {block.events.map((e) => (
          // The key includes the saved value, so the input resets when it changes.
          <EventRow key={`${e.key}-${e.probability}-${e.is_default}`} e={e} onChanged={onChanged} />
        ))}
      </ul>

      <div className="form-actions">
        <span className="muted">
          {models.error ??
            (fitted.length === 0
              ? 'Goals model: not fitted yet. Import the match data (see the README), then fit it.'
              : `Goals model: ${fitted.map((m) => `${m.name} fitted ${day(m.fitted_at)} on results to ${day(m.data_through)}`).join('; ')}.`)}
        </span>
        <span className="spacer" />
        <button type="button" className="secondary" onClick={refit} disabled={refitting}>
          {refitting ? 'Fitting…' : fitted.length === 0 ? 'Fit the model' : 'Refit'}
        </button>
      </div>
      {refitError && <p className="error">{refitError}</p>}
    </section>
  )
}

interface MatchRowProps {
  m: MatchProbability
  models: GoalModels | null
  leagueName: (code: string) => string
  onChanged: () => void
}

function MatchRow({ m, models, leagueName, onChanged }: MatchRowProps) {
  const [editing, setEditing] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const started = m.kickoff_status === 'started'

  async function save(source: SourceChoice, league: string | null, home: string | null, away: string | null) {
    setError(null)
    try {
      await apiCall('PUT', `/api/matches/${m.match_id}/probability-settings`, {
        source,
        league,
        home_team: home,
        away_team: away,
      })
      setEditing(false)
      onChanged()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  return (
    <li>
      <div className="probability-row">
        <div className="probability-main">
          <strong>{m.label}</strong>
          <span className="muted">
            {/* The note above already gives the full reason. */}
            {m.source ? describeSource(m, leagueName) : started ? 'Kicked off: no pre-match source' : 'No source'}
          </span>
          <span className="muted">
            {m.kickoff ? `Kick-off ${shortDate(m.kickoff)}` : 'Kick-off time unknown (link the match on the Markets tab)'}
          </span>
          {m.league && (
            <span className="muted">
              Model teams: {m.model_home_team} v {m.model_away_team} ({leagueName(m.league)})
            </span>
          )}
        </div>
        {m.expected_home_goals !== null && m.expected_away_goals !== null && (
          <div className="probability-goals">
            <span className="muted">Expected goals</span>
            <strong>
              {m.expected_home_goals.toFixed(2)} – {m.expected_away_goals.toFixed(2)}
            </strong>
          </div>
        )}
        <select
          aria-label={`Probability source for ${m.label}`}
          value={m.choice}
          onChange={(e) => save(e.target.value as SourceChoice, m.league, m.model_home_team, m.model_away_team)}
        >
          {(Object.keys(CHOICE_LABELS) as SourceChoice[]).map((c) => (
            <option key={c} value={c}>
              {CHOICE_LABELS[c]}
            </option>
          ))}
        </select>
        <button type="button" className="secondary" onClick={() => setEditing((v) => !v)} aria-expanded={editing}>
          {m.league ? 'Change teams' : 'Pick teams'}
        </button>
      </div>
      {m.warnings.map((w) => (
        <p key={w} className="probability-warning">
          <span aria-hidden="true">⚠</span> {w}
        </p>
      ))}
      {editing && models && (
        <TeamPicker
          m={m}
          models={models}
          onSave={(league, home, away) => save(m.choice, league, home, away)}
          onCancel={() => setEditing(false)}
        />
      )}
      {error && <p className="error">{error}</p>}
    </li>
  )
}

function EventRow({ e, onChanged }: { e: EventProbability; onChanged: () => void }) {
  // Up to one decimal, so a saved 12.5% shows as typed.
  const saved = String(Math.round(e.probability * 1000) / 10)
  const [text, setText] = useState(saved)
  const [error, setError] = useState<string | null>(null)

  async function save(probability: number | null) {
    setError(null)
    try {
      await apiCall('PUT', '/api/event-probability', { match_id: e.match_id, description: e.description, probability })
      onChanged()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  function commit() {
    if (text.trim() === saved) return
    const value = Number(text)
    if (text.trim() === '' || !Number.isFinite(value) || value < 0 || value > 100) {
      return setError('Enter a percentage from 0 to 100.')
    }
    void save(value / 100)
  }

  return (
    <li>
      <div className="probability-row">
        <div className="probability-main">
          <strong>{e.description}: Yes</strong>
          <span className="muted">{e.match_label}</span>
        </div>
        <label className="event-estimate">
          <span className="muted">{e.is_default ? 'Your estimate (still the 50% default)' : 'Your estimate'}</span>
          <span>
            <input
              className="percent-input"
              inputMode="decimal"
              aria-label={`Your estimate that ${e.description} happens, in percent`}
              value={text}
              onChange={(ev) => setText(ev.target.value)}
              onBlur={commit}
              onKeyDown={(ev) => ev.key === 'Enter' && ev.currentTarget.blur()}
            />{' '}
            %
          </span>
        </label>
        {!e.is_default && (
          <button type="button" className="link" onClick={() => save(null)}>
            Reset to 50%
          </button>
        )}
      </div>
      {e.warning && (
        <p className="probability-warning">
          <span aria-hidden="true">⚠</span> {e.warning}
        </p>
      )}
      {error && <p className="error">{error}</p>}
    </li>
  )
}
