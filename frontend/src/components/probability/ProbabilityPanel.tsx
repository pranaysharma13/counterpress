import { useState } from 'react'
import { apiCall } from '../../api'
import type { EventProbability, GoalModels, MatchProbability, ProbabilityBlock, SourceChoice } from '../../api'
import { useResource } from '../../useResource'
import { shortDate } from '../markets/marketsText'
import { CHOICE_LABELS, describeSource, missingLines } from './probabilityText'
import LiveScoreForm from './LiveScoreForm'
import { whenText } from './liveText'
import ModelStatus from './ModelStatus'
import TeamPicker from './TeamPicker'
import WithCode from './WithCode'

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
      <h2>{block.in_play ? 'In-play probabilities' : 'Pre-match probabilities'}</h2>
      <p className="hint">
        How likely each final score is, from Pinnacle&apos;s pre-match odds or from a model of past goals and shots.
        Once a match has started, enter the score and minute: they&apos;re then used for the goals still to come. Matches
        and custom events are treated as independent of each other, which is a simplification, above all for an event on
        the same match.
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

      {block.matches.some((m) => m.kickoff_status === 'started') && (
        <div className="note">
          <strong>What a live score can&apos;t tell the model:</strong>
          <ul>
            <li>After a red card, set the match to Off.</li>
            {!block.adjusted_for_lead && <li>It may slightly overrate a team that&apos;s ahead.</li>}
            <li>If VAR rules out a goal, correct the score. The final scores it removed come back.</li>
            <li>It covers 90 minutes plus added time, not extra time.</li>
          </ul>
        </div>
      )}

      {block.adjusted_for_lead && (
        <p className="note">
          <strong>In-play numbers are adjusted for who is ahead:</strong> teams that are behind usually score a little more
          than normal, and level or leading teams a little less. This was measured at half-time only, so other minutes are
          an assumption. Leading teams may still be somewhat overrated.
          {block.matches.some((m) => m.live && m.model?.kind === 'shots') &&
            ' The shots model was tested before kick-off only, not together with this adjustment.'}
        </p>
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

      <div className="form-actions model-actions">
        {models.error ? <p className="muted">{models.error}</p> : models.data && <ModelStatus models={models.data} />}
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
  const [scoring, setScoring] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const started = m.kickoff_status === 'started'
  // With a known kick-off still ahead there's no score to enter.
  const canScore = m.kickoff === null || m.kickoff_status !== 'upcoming'

  async function clearScore() {
    setError(null)
    try {
      await apiCall('DELETE', `/api/matches/${m.match_id}/live-score`)
      setScoring(false)
      onChanged()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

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
            {m.source ? describeSource(m, leagueName) : started && !m.live ? 'Kicked off: no live score yet' : 'No source'}
          </span>
          <span className="muted">
            {m.kickoff ? `Kick-off ${shortDate(m.kickoff)}` : 'Kick-off time unknown (link the match on the Markets tab)'}
          </span>
          {m.league && (
            <span className="muted">
              Model teams: {m.model_home_team} v {m.model_away_team} ({leagueName(m.league)})
            </span>
          )}
          {m.live && (
            <span>
              Live: {m.home_team} {m.live.home_goals}-{m.live.away_goals} {m.away_team} {whenText(m.live)}
            </span>
          )}
        </div>
        {m.expected_home_goals !== null && m.expected_away_goals !== null && (
          <div className="probability-goals">
            <span className="muted">{m.live ? 'Goals still to come' : 'Expected goals'}</span>
            <strong>
              {(m.expected_home_goals * (m.live?.share_left ?? 1) * (m.live?.home_multiplier ?? 1)).toFixed(2)} –{' '}
              {(m.expected_away_goals * (m.live?.share_left ?? 1) * (m.live?.away_multiplier ?? 1)).toFixed(2)}
            </strong>
            {m.live && (
              <span className="muted">
                {m.expected_home_goals.toFixed(2)} – {m.expected_away_goals.toFixed(2)} at kick-off
              </span>
            )}
          </div>
        )}
        {canScore && (
          <button type="button" className="secondary" onClick={() => setScoring((v) => !v)} aria-expanded={scoring}>
            {m.live ? 'Update score' : 'Enter live score'}
          </button>
        )}
        {m.live && (
          <button type="button" className="link danger" onClick={clearScore} aria-label={`Clear the live score of ${m.label}`}>
            Clear
          </button>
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
      {m.model?.fallback && (
        <p className="probability-warning">
          <span aria-hidden="true">⚠</span> Using the goals model: <WithCode text={m.model.fallback} />.
        </p>
      )}
      {m.warnings.map((w) => (
        <p key={w} className="probability-warning">
          <span aria-hidden="true">⚠</span> {w}
        </p>
      ))}
      {scoring && canScore && (
        <LiveScoreForm
          m={m}
          onSaved={() => {
            setScoring(false)
            onChanged()
          }}
          onCancel={() => setScoring(false)}
        />
      )}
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
