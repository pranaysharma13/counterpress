// Table pieces shared by the Exposure and Hedge scenario tables.
import type { CustomEvent, ExposureLeg, UncertainMatch, YesNo } from '../../api'
import { describeMatchScenario, exampleScores, FIRST_ROWS, scoresTooltip } from './scenarioText'

interface DimensionProps {
  matches: UncertainMatch[]
  events: CustomEvent[]
}

/** One header cell per uncertain match and per custom event. */
export function DimensionHeaders({ matches, events }: DimensionProps) {
  return (
    <>
      {matches.map((m) => (
        <th key={m.match_id} className="text-left">
          {m.label}
        </th>
      ))}
      {events.map((e) => (
        <th key={e.key} className="text-left">
          {e.description}
          <span className="th-sub">{e.match_label}</span>
        </th>
      ))}
    </>
  )
}

interface DimensionCellsProps extends DimensionProps {
  scenario: { match_scenarios: number[]; events: YesNo[] }
  legs: Map<number, ExposureLeg>
}

/** What happens in each match (with example scores) and each event, for one row. */
export function DimensionCells({ matches, events, scenario, legs }: DimensionCellsProps) {
  return (
    <>
      {matches.map((m, j) => {
        const ms = m.scenarios[scenario.match_scenarios[j]]
        return (
          <td key={m.match_id} className="text-left" title={scoresTooltip(ms)}>
            {describeMatchScenario(ms, m.leg_ids, legs)}
            <span className="cell-sub">{exampleScores(ms)}</span>
          </td>
        )
      })}
      {events.map((e, j) => (
        <td key={e.key} className="text-left">
          {scenario.events[j] === 'yes' ? 'Yes' : 'No'}
        </td>
      ))}
    </>
  )
}

interface ExpandButtonProps {
  open: boolean
  onClick: () => void
}

export function ExpandButton({ open, onClick }: ExpandButtonProps) {
  return (
    <button type="button" className="link expand" aria-expanded={open} aria-label={open ? 'Hide bets' : 'Show bets'} onClick={onClick}>
      {open ? '▾' : '▸'}
    </button>
  )
}

interface ShowAllFooterProps {
  shown: number
  total: number
  showAll: boolean
  onToggle: () => void
}

/** "Showing 100 of 308 scenarios [Show all]". Nothing when everything fits. */
export function ShowAllFooter({ shown, total, showAll, onToggle }: ShowAllFooterProps) {
  if (total <= FIRST_ROWS) return null
  return (
    <div className="table-footer">
      <span className="muted">
        Showing {shown} of {total} scenarios
      </span>
      <button type="button" className="secondary" onClick={onToggle}>
        {showAll ? `Show first ${FIRST_ROWS}` : `Show all (${total})`}
      </button>
    </div>
  )
}
