import { Fragment } from 'react'
import type { HedgeResult } from '../../api'
import { chance, money, signedMoney } from '../../format'
import { stage } from '../probability/liveText'
import { describeLeg } from '../../legs'
import { DimensionCells, DimensionHeaders, ExpandButton, ShowAllFooter } from '../exposure/scenarioParts'
import { describeBet, legMap, tone, useScenarioRows } from '../exposure/scenarioText'

interface Props {
  result: HedgeResult
}

/** Every scenario with the open bets' P/L before hedging, what the hedges add, and the total after. */
export default function HedgeScenarioTable({ result }: Props) {
  const { rows, showAll, toggleShowAll, isExpanded, toggle } = useScenarioRows(result.scenarios)
  const legs = legMap(result.bets, result.candidates)
  const probs = result.probability.scenario_probabilities
  const columnCount = 4 + result.matches.length + result.events.length + (probs ? 1 : 0)
  // Only hedges with a stake appear in the per-row breakdown.
  const used = result.candidates.map((c, j) => ({ c, j })).filter(({ c }) => c.stake > 0)

  return (
    <>
      <div className="table-scroll">
        <table className="scenario-table">
          <thead>
            <tr>
              <th aria-label="Details" />
              <DimensionHeaders matches={result.matches} events={result.events} />
              {probs && (
                <th>
                  Chance<span className="th-sub">{stage(result.probability.in_play)}</span>
                </th>
              )}
              <th>Before</th>
              <th>Hedges</th>
              <th>After</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((scenario, i) => {
              const isOpen = isExpanded(i)
              const classes = ['scenario-row', isOpen && 'open', scenario.binding && 'binding'].filter(Boolean).join(' ')
              return (
                <Fragment key={i}>
                  <tr className={classes} title={scenario.binding ? 'At the new worst case' : undefined}>
                    <td>
                      <ExpandButton open={isOpen} onClick={() => toggle(i)} />
                    </td>
                    <DimensionCells matches={result.matches} events={result.events} scenario={scenario} legs={legs} />
                    {probs && <td>{chance(probs[i])}</td>}
                    <td className={tone(scenario.before)}>{signedMoney(scenario.before)}</td>
                    <td className={tone(scenario.hedges)}>{signedMoney(scenario.hedges)}</td>
                    <td className={tone(scenario.after)}>{signedMoney(scenario.after)}</td>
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
                            {result.bets.map((bet, k) => (
                              <tr key={bet.id}>
                                <td>{describeBet(bet)}</td>
                                <td>{money(bet.stake)}</td>
                                <td className={tone(scenario.bet_profits[k])}>{signedMoney(scenario.bet_profits[k])}</td>
                              </tr>
                            ))}
                            {used.map(({ c, j }) => (
                              <tr key={c.leg_id}>
                                <td>Hedge: {describeLeg(c)}</td>
                                <td>{money(c.stake)}</td>
                                <td className={tone(scenario.hedge_profits[j])}>{signedMoney(scenario.hedge_profits[j])}</td>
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
      <ShowAllFooter shown={rows.length} total={result.scenarios.length} showAll={showAll} onToggle={toggleShowAll} />
    </>
  )
}
