// Text and state helpers shared by the Exposure and Hedge scenario tables.
// (Components live in scenarioParts.tsx; this file has no components, which keeps
// React's fast refresh happy.)
import { useState } from 'react'
import type { ExposureBet, ExposureLeg, HedgeCandidate, MatchScenario } from '../../api'
import { describeLeg, RESULT_LABELS } from '../../legs'

export const FIRST_ROWS = 100

/** CSS class for a profit/loss number. */
export function tone(n: number): string {
  return n > 0 ? 'positive' : n < 0 ? 'negative' : ''
}

/** Leg id -> leg, for every open bet's legs (and hedge candidates, which have negative ids). */
export function legMap(bets: ExposureBet[], candidates: HedgeCandidate[] = []): Map<number, ExposureLeg> {
  const legs = new Map<number, ExposureLeg>()
  for (const bet of bets) for (const leg of bet.legs) legs.set(leg.id, leg)
  for (const c of candidates) legs.set(c.leg_id, { ...c, id: c.leg_id })
  return legs
}

/** e.g. "Arsenal to win: Won · Draw (hedge): Lost". Candidates have negative ids. */
export function describeMatchScenario(scenario: MatchScenario, legIds: number[], legs: Map<number, ExposureLeg>): string {
  return legIds
    .map((id) => {
      const leg = legs.get(id)
      const result = scenario.leg_results[String(id)]
      const hedge = id < 0 ? ' (hedge)' : ''
      return leg && result ? `${describeLeg(leg)}${hedge}: ${RESULT_LABELS[result]}` : ''
    })
    .filter(Boolean)
    .join(' · ')
}

/** e.g. "0-0, 1-1" or "1-0, 2-0, 2-1, 3-0, 3-1 +16 more". Shown in the cell, so it works on touch screens. */
export function exampleScores(scenario: MatchScenario): string {
  const examples = scenario.example_scores.map(([h, a]) => `${h}-${a}`).join(', ')
  const more = scenario.score_count - scenario.example_scores.length
  return more > 0 ? `${examples} +${more} more` : examples
}

/** e.g. "4 scores, e.g. 1-1, 2-2, 0-0" */
export function scoresTooltip(scenario: MatchScenario): string {
  const examples = scenario.example_scores.map(([h, a]) => `${h}-${a}`).join(', ')
  const count = scenario.score_count === 1 ? '1 score' : `${scenario.score_count} scores`
  return `${count}, e.g. ${examples}`
}

export function describeBet(bet: ExposureBet): string {
  const kind = bet.legs.length > 1 ? `${bet.legs.length}-leg parlay` : 'Single'
  return `${kind} #${bet.id}: ${bet.legs.map(describeLeg).join(' + ')}`
}

/** Which rows are expanded, and whether all rows (not just the first 100) are shown. */
export function useScenarioRows<T>(scenarios: T[]) {
  const [showAll, setShowAll] = useState(false)
  const [expanded, setExpanded] = useState<Set<number>>(new Set())

  function toggle(i: number) {
    setExpanded((prev) => {
      const next = new Set(prev)
      if (next.has(i)) next.delete(i)
      else next.add(i)
      return next
    })
  }

  return {
    rows: showAll ? scenarios : scenarios.slice(0, FIRST_ROWS),
    showAll,
    toggleShowAll: () => setShowAll((v) => !v),
    isExpanded: (i: number) => expanded.has(i),
    toggle,
  }
}
