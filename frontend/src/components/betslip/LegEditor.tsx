import type { Market, Match } from '../../api'
import { MARKET_DEFAULTS, MARKET_LABELS, MARKETS, MARKETS_WITH_LINE } from '../../legs'
import type { LegDraft } from '../../legs'
import OddsInput from '../OddsInput'

interface Props {
  index: number
  draft: LegDraft
  matches: Match[]
  canRemove: boolean
  onChange: (draft: LegDraft) => void
  onRemove: () => void
  title?: string // shown as "<title> 1"; the Hedge page uses "Candidate"
}

export default function LegEditor({ index, draft, matches, canRemove, onChange, onRemove, title = 'Leg' }: Props) {
  const match = matches.find((m) => String(m.id) === draft.matchId)
  const home = match?.home_team ?? 'Home'
  const away = match?.away_team ?? 'Away'
  const set = (patch: Partial<LegDraft>) => onChange({ ...draft, ...patch })

  function changeMarket(market: Market) {
    set({ market, ...MARKET_DEFAULTS[market], description: '' })
  }

  const [scoreHome, scoreAway] = draft.selection.split('-')

  return (
    <fieldset className="leg">
      <legend>
        {title} {index + 1}
        {canRemove && (
          <button type="button" className="link" onClick={onRemove}>
            Remove
          </button>
        )}
      </legend>

      <div className="leg-grid">
        <div className="field">
          <label htmlFor={`${draft.key}-match`}>Match</label>
          <select id={`${draft.key}-match`} value={draft.matchId} onChange={(e) => set({ matchId: e.target.value })}>
            {matches.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label} ({m.match_date})
              </option>
            ))}
          </select>
        </div>

        <div className="field">
          <label htmlFor={`${draft.key}-market`}>Market</label>
          <select id={`${draft.key}-market`} value={draft.market} onChange={(e) => changeMarket(e.target.value as Market)}>
            {MARKETS.map((m) => (
              <option key={m} value={m}>
                {MARKET_LABELS[m]}
              </option>
            ))}
          </select>
        </div>

        {/* The selection controls depend on the market. */}
        {draft.market === 'match_result' && (
          <Choice
            id={`${draft.key}-sel`}
            label="Pick"
            value={draft.selection}
            onChange={(selection) => set({ selection })}
            options={[
              ['home', home],
              ['draw', 'Draw'],
              ['away', away],
            ]}
          />
        )}
        {draft.market === 'over_under' && (
          <Choice
            id={`${draft.key}-sel`}
            label="Pick"
            value={draft.selection}
            onChange={(selection) => set({ selection })}
            options={[
              ['over', 'Over'],
              ['under', 'Under'],
            ]}
          />
        )}
        {(draft.market === 'btts' || draft.market === 'custom') && (
          <Choice
            id={`${draft.key}-sel`}
            label="Pick"
            value={draft.selection}
            onChange={(selection) => set({ selection })}
            options={[
              ['yes', 'Yes'],
              ['no', 'No'],
            ]}
          />
        )}
        {draft.market === 'handicap' && (
          <Choice
            id={`${draft.key}-sel`}
            label="Team"
            value={draft.selection}
            onChange={(selection) => set({ selection })}
            options={[
              ['home', home],
              ['away', away],
            ]}
          />
        )}
        {draft.market === 'correct_score' && (
          <div className="field">
            <span className="label">Score ({home} – {away})</span>
            <div className="score-inputs">
              <input
                aria-label={`${home} goals`}
                type="number"
                min={0}
                max={99}
                value={scoreHome ?? ''}
                onChange={(e) => set({ selection: `${e.target.value}-${scoreAway ?? ''}` })}
              />
              <span>–</span>
              <input
                aria-label={`${away} goals`}
                type="number"
                min={0}
                max={99}
                value={scoreAway ?? ''}
                onChange={(e) => set({ selection: `${scoreHome ?? ''}-${e.target.value}` })}
              />
            </div>
          </div>
        )}

        {MARKETS_WITH_LINE.includes(draft.market) && (
          <div className="field">
            <label htmlFor={`${draft.key}-line`}>{draft.market === 'handicap' ? 'Handicap' : 'Goals line'}</label>
            <input
              id={`${draft.key}-line`}
              inputMode="decimal"
              placeholder={draft.market === 'handicap' ? '-0.25' : '2.5'}
              value={draft.line}
              onChange={(e) => set({ line: e.target.value })}
            />
          </div>
        )}

        {draft.market === 'custom' && (
          <div className="field span-2">
            <label htmlFor={`${draft.key}-desc`}>Event</label>
            <input
              id={`${draft.key}-desc`}
              placeholder={`e.g. Next corner: ${home}`}
              maxLength={120}
              value={draft.description}
              onChange={(e) => set({ description: e.target.value })}
            />
          </div>
        )}

        <OddsInput label="Odds" value={draft.odds} onChange={(odds) => set({ odds })} />
      </div>
    </fieldset>
  )
}

interface ChoiceProps {
  id: string
  label: string
  value: string
  options: [string, string][]
  onChange: (value: string) => void
}

function Choice({ id, label, value, options, onChange }: ChoiceProps) {
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <select id={id} value={value} onChange={(e) => onChange(e.target.value)}>
        {options.map(([v, text]) => (
          <option key={v} value={v}>
            {text}
          </option>
        ))}
      </select>
    </div>
  )
}
