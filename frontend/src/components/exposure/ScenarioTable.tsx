import { Fragment } from 'react'
import type { Exposure } from '../../api'
import { chance, money, signedMoney } from '../../format'
import { stage } from '../probability/liveText'
import { DimensionCells, DimensionHeaders, ExpandButton, ShowAllFooter } from './scenarioParts'
import { describeBet, legMap, tone, useScenarioRows } from './scenarioText'

interface Props {
  exposure: Exposure
}

export default function ScenarioTable({ exposure }: Props) {
  const { rows, showAll, toggleShowAll, isExpanded, toggle } = useScenarioRows(exposure.scenarios)
  // Leg details are sent once, with the bets; rows refer to legs by id.
  const legs = legMap(exposure.bets)
  const probs = exposure.probability?.scenario_probabilities ?? null
  const columnCount = 2 + exposure.matches.length + exposure.events.length + (probs ? 1 : 0)

  return (
    <>
      <div className="table-scroll">
        <table className="scenario-table">
          <thead>
            <tr>
              <th aria-label="Details" />
              <DimensionHeaders matches={exposure.matches} events={exposure.events} />
              {probs && (
                <th>
                  Chance<span className="th-sub">{stage(exposure.probability?.in_play ?? false)}</span>
                </th>
              )}
              <th>Total P/L</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((scenario, i) => {
              const isOpen = isExpanded(i)
              return (
                <Fragment key={i}>
                  <tr className={isOpen ? 'scenario-row open' : 'scenario-row'}>
                    <td>
                      <ExpandButton open={isOpen} onClick={() => toggle(i)} />
                    </td>
                    <DimensionCells matches={exposure.matches} events={exposure.events} scenario={scenario} legs={legs} />
                    {probs && <td>{chance(probs[i])}</td>}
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
      <ShowAllFooter shown={rows.length} total={exposure.scenarios.length} showAll={showAll} onToggle={toggleShowAll} />
    </>
  )
}
