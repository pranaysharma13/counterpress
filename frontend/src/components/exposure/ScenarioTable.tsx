import { Fragment, useState } from 'react'
import type { Exposure, ExposureBet, ExposureLeg, MatchScenario } from '../../api'
import { money, signedMoney } from '../../format'
import { describeLeg, RESULT_LABELS } from '../../legs'

const FIRST_ROWS = 100

interface Props {
  exposure: Exposure
}

function tone(n: number): string {
  return n > 0 ? 'positive' : n < 0 ? 'negative' : ''
}

/** e.g. "Arsenal to win: Won · Over 2.5 goals: Lost" */
function describeMatchScenario(scenario: MatchScenario, legIds: number[], legs: Map<number, ExposureLeg>): string {
  return legIds
    .map((id) => {
      const leg = legs.get(id)
      const result = scenario.leg_results[String(id)]
      return leg && result ? `${describeLeg(leg)}: ${RESULT_LABELS[result]}` : ''
    })
    .filter(Boolean)
    .join(' · ')
}

/** e.g. "0-0, 1-1" or "1-0, 2-0, 2-1, 3-0, 3-1 +16 more". Shown in the cell, so it works on touch screens. */
function exampleScores(scenario: MatchScenario): string {
  const examples = scenario.example_scores.map(([h, a]) => `${h}-${a}`).join(', ')
  const more = scenario.score_count - scenario.example_scores.length
  return more > 0 ? `${examples} +${more} more` : examples
}

/** e.g. "4 scores, e.g. 1-1, 2-2, 0-0" */
function scoresTooltip(scenario: MatchScenario): string {
  const examples = scenario.example_scores.map(([h, a]) => `${h}-${a}`).join(', ')
  const count = scenario.score_count === 1 ? '1 score' : `${scenario.score_count} scores`
  return `${count}, e.g. ${examples}`
}

function describeBet(bet: ExposureBet): string {
  const kind = bet.legs.length > 1 ? `${bet.legs.length}-leg parlay` : 'Single'
  return `${kind} #${bet.id}: ${bet.legs.map(describeLeg).join(' + ')}`
}

export default function ScenarioTable({ exposure }: Props) {
  const [showAll, setShowAll] = useState(false)
  const [expanded, setExpanded] = useState<Set<number>>(new Set())

  // Leg details are sent once, with the bets; rows refer to legs by id.
  const legs = new Map<number, ExposureLeg>()
  for (const bet of exposure.bets) for (const leg of bet.legs) legs.set(leg.id, leg)

  const rows = showAll ? exposure.scenarios : exposure.scenarios.slice(0, FIRST_ROWS)
  const columnCount = 2 + exposure.matches.length + exposure.events.length

  function toggle(i: number) {
    setExpanded((prev) => {
      const next = new Set(prev)
      if (next.has(i)) next.delete(i)
      else next.add(i)
      return next
    })
  }

  return (
    <>
      <div className="table-scroll">
        <table className="scenario-table">
          <thead>
            <tr>
              <th aria-label="Details" />
              {exposure.matches.map((m) => (
                <th key={m.match_id} className="text-left">
                  {m.label}
                </th>
              ))}
              {exposure.events.map((e) => (
                <th key={e.key} className="text-left">
                  {e.description}
                  <span className="th-sub">{e.match_label}</span>
                </th>
              ))}
              <th>Total P/L</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((scenario, i) => {
              const isOpen = expanded.has(i)
              return (
                <Fragment key={i}>
                  <tr className={isOpen ? 'scenario-row open' : 'scenario-row'}>
                    <td>
                      <button
                        type="button"
                        className="link expand"
                        aria-expanded={isOpen}
                        aria-label={isOpen ? 'Hide bets' : 'Show bets'}
                        onClick={() => toggle(i)}
                      >
                        {isOpen ? '▾' : '▸'}
                      </button>
                    </td>
                    {exposure.matches.map((m, j) => {
                      const ms = m.scenarios[scenario.match_scenarios[j]]
                      return (
                        <td key={m.match_id} className="text-left" title={scoresTooltip(ms)}>
                          {describeMatchScenario(ms, m.leg_ids, legs)}
                          <span className="cell-sub">{exampleScores(ms)}</span>
                        </td>
                      )
                    })}
                    {exposure.events.map((e, j) => (
                      <td key={e.key} className="text-left">
                        {scenario.events[j] === 'yes' ? 'Yes' : 'No'}
                      </td>
                    ))}
                    <td className={tone(scenario.total)}>{signedMoney(scenario.total)}</td>
                  </tr>
                  {isOpen && (
                    <tr className="scenario-detail">
                      <td colSpan={columnCount}>
                        <table>
                          <thead>
                            <tr>
                              <th>Bet</th>
                              <th>Stake</th>
                              <th>Profit</th>
                            </tr>
                          </thead>
                          <tbody>
                            {exposure.bets.map((bet, k) => (
                              <tr key={bet.id}>
                                <td>{describeBet(bet)}</td>
                                <td>{money(bet.stake)}</td>
                                <td className={tone(scenario.bet_profits[k])}>{signedMoney(scenario.bet_profits[k])}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </td>
                    </tr>
                  )}
                </Fragment>
              )
            })}
          </tbody>
        </table>
      </div>
      {exposure.scenarios.length > FIRST_ROWS && (
        <div className="table-footer">
          <span className="muted">
            Showing {rows.length} of {exposure.scenarios.length} scenarios
          </span>
          <button type="button" className="secondary" onClick={() => setShowAll((v) => !v)}>
            {showAll ? `Show first ${FIRST_ROWS}` : `Show all (${exposure.scenarios.length})`}
          </button>
        </div>
      )}
    </>
  )
}
