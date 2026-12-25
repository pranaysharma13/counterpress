import { useState } from 'react'
import type { GoalModels, MatchProbability, ModelSuggestion } from '../../api'
import { useResource } from '../../useResource'

interface Props {
  m: MatchProbability
  models: GoalModels
  onSave: (league: string | null, home: string | null, away: string | null) => void
  onCancel: () => void
}

/** Pick the league and which of its current teams this match is. Starts from a suggestion. */
export default function TeamPicker({ m, models, onSave, onCancel }: Props) {
  const suggestion = useResource<ModelSuggestion | null>(`/api/matches/${m.match_id}/model-suggestion`)
  // null = not touched yet, so show the saved choice or the suggestion.
  const [picked, setPicked] = useState<{ league: string; home: string; away: string } | null>(null)

  const s = suggestion.data
  const starting = m.league
    ? { league: m.league, home: m.model_home_team ?? '', away: m.model_away_team ?? '' }
    : s
      ? { league: s.league, home: s.home_team, away: s.away_team }
      : { league: '', home: '', away: '' }
  const value = picked ?? starting
  const teams = models.models.find((x) => x.league === value.league)?.teams ?? []
  const complete = value.league !== '' && value.home !== '' && value.away !== ''

  if (models.models.length === 0) {
    return <p className="muted">Fit the goals model first (button below).</p>
  }

  const teamSelect = (side: 'home' | 'away', name: string) => (
    <div className="field">
      <label htmlFor={`${side}-${m.match_id}`}>{name} is</label>
      <select
        id={`${side}-${m.match_id}`}
        value={value[side]}
        disabled={teams.length === 0}
        onChange={(e) => setPicked({ ...value, [side]: e.target.value })}
      >
        <option value="">Pick a team</option>
        {teams.map((t) => (
          <option key={t.name} value={t.name}>
            {t.name}
            {t.low_confidence ? ' (few matches)' : ''}
          </option>
        ))}
      </select>
    </div>
  )

  return (
    <div className="team-picker">
      {!m.league && s && !picked && <p className="muted">Suggested from the names. Check it before you save.</p>}
      <div className="team-grid">
        <div className="field">
          <label htmlFor={`league-${m.match_id}`}>League</label>
          <select
            id={`league-${m.match_id}`}
            value={value.league}
            onChange={(e) => setPicked({ league: e.target.value, home: '', away: '' })}
          >
            <option value="">None (e.g. Champions League)</option>
            {models.models.map((x) => (
              <option key={x.league} value={x.league}>
                {x.name}
              </option>
            ))}
          </select>
        </div>
        {teamSelect('home', m.home_team)}
        {teamSelect('away', m.away_team)}
      </div>
      <div className="form-actions">
        {m.league && (
          <button type="button" className="link danger" onClick={() => onSave(null, null, null)}>
            Remove teams
          </button>
        )}
        <span className="spacer" />
        <button type="button" className="secondary" onClick={onCancel}>
          Cancel
        </button>
        <button type="button" className="primary" disabled={!complete} onClick={() => onSave(value.league, value.home, value.away)}>
          Save teams
        </button>
      </div>
    </div>
  )
}
