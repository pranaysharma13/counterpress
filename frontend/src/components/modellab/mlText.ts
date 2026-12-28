// Words for the machine-learning part of the Model Lab. Like labText.ts, every sentence is chosen
// by the numbers, so a bad result reads as a bad result.

import type { MlCandidate, MlChoice, MlComparison, MlDifference, MlForecast, MlKind, MlMarket, MlTest } from '../../api'
import { percent } from '../../format'
import { droppedText, VERDICTS } from './labText'

export const ML_NAMES: Record<MlForecast, string> = {
  goals_model: 'Goals model',
  no_shots: 'Regression without shots',
  regression: 'Regression with shots',
  boosting: 'Boosting with shots',
  pinnacle: 'Pinnacle closing odds',
  average: 'Market-average closing odds',
}

export const MARKET_NAMES: Record<MlMarket, string> = { result: 'Match result', over_under: 'Over/under 2.5' }
export const MARKETS: MlMarket[] = ['result', 'over_under']

export function candidateText(c: MlCandidate): string {
  const parts = [ML_NAMES[c.kind]]
  if (c.half_life !== null) parts.push(`half-life ${c.half_life} days`)
  parts.push(c.kind === 'boosting' ? `${c.trees} trees with ${c.leaves} leaves` : `strength ${c.alpha}`)
  return parts.join(', ')
}

export function sameCandidate(a: MlCandidate, b: MlCandidate): boolean {
  return a.kind === b.kind && a.half_life === b.half_life && a.alpha === b.alpha && a.trees === b.trees && a.leaves === b.leaves
}

export function findDifference(
  comparison: MlComparison,
  market: MlMarket,
  forecast: MlForecast,
  versus: MlForecast,
): MlDifference | undefined {
  return comparison[market].differences.find((d) => d.forecast === forecast && d.versus === versus)
}

/** The name in the middle of a sentence. Only the bookmaker keeps its capital. */
export function inSentence(name: MlForecast): string {
  return name === 'pinnacle' ? ML_NAMES[name] : ML_NAMES[name].toLowerCase()
}

/** "None left out.", or the reasons per market */
export function leftOutText(comparison: MlComparison): string {
  const some = MARKETS.filter((m) => Object.keys(comparison[m].dropped).length > 0)
  if (some.length === 0) return 'None left out.'
  return some.map((m) => `For ${MARKET_NAMES[m].toLowerCase()}, ${droppedText(comparison[m].dropped)}`).join(' ')
}

/** "clearly better on match results, no clear difference on over/under 2.5" */
function onBothMarkets(comparison: MlComparison, forecast: MlForecast, versus: MlForecast): string | null {
  const [result, overUnder] = MARKETS.map((m) => findDifference(comparison, m, forecast, versus)?.verdict)
  if (!result || !overUnder) return null
  if (result === overUnder) return `${VERDICTS[result]} on match results and on over/under 2.5`
  return `${VERDICTS[result]} on match results, ${VERDICTS[overUnder]} on over/under 2.5`
}

/** The conclusion and why, e.g. "Switch to …: against the goals model, clearly better on match results, …" */
export function testSentence(test: MlTest): string {
  const name = inSentence(test.chosen.kind)
  const found = onBothMarkets(test.every_match, test.chosen.kind, 'goals_model')
  return test.decision === 'switch'
    ? `Switch to the ${name}: against the goals model, ${found}.`
    : `Keep the goals model: against it, the ${name} shows ${found}.`
}

/** What else the test says, for information: shots or not, and the market. */
export function testDetails(test: MlTest): string[] {
  const { kind } = test.chosen
  const shots = onBothMarkets(test.every_match, kind, 'no_shots')
  const market = onBothMarkets(test.with_odds, kind, 'average')
  return [
    ...(shots ? [`With shots against without them: ${shots}.`] : []),
    ...(market ? [`Against the market’s closing odds: ${market}.`] : []),
  ]
}

export function choiceSentence(choice: MlChoice): string {
  return `Best of the ${choice.candidates.length} tried: ${candidateText(choice.chosen)}.`
}

export function mlEdgeWarnings(choice: MlChoice): string[] {
  const words = { half_life: 'half-life', alpha: 'strength', trees: 'number of trees' }
  return (Object.entries(choice.on_edge) as [MlKind, (keyof typeof words)[]][])
    .filter(([, edges]) => edges.length > 0)
    .map(
      ([kind, edges]) =>
        `${ML_NAMES[kind]}: the best ${edges.map((e) => words[e]).join(' and ')} ${edges.length > 1 ? 'are' : 'is'} on the edge ` +
        'of the range that was tried, so an even better value may lie outside it.',
    )
}

const SHOTS = ['log shots', 'log on target', 'log corners']

/** What the regression with shots learned. The inputs are logs, so a weight b means that 10% more
 *  of an input goes with 1.1^b times the goals. */
export function learned(weights: Record<string, number>): string[] {
  const change = (share: number) => `${percent(Math.abs(share), 1)} ${share >= 0 ? 'more' : 'fewer'} goals`
  const tenPercentMore = (names: string[]) =>
    change(Math.expm1(names.reduce((sum, name) => sum + weights[name], 0) * Math.log(1.1)))
  // Histories go in as log(1 + weighted matches).
  const longHistory = (name: string) => change(Math.expm1(weights[name] * Math.log((1 + 40) / (1 + 10))))
  return [
    `10% more expected goals from the goals model goes with ${tenPercentMore(['log goals model'])}.`,
    `10% more expected shots goes with ${tenPercentMore(SHOTS.slice(0, 1))}.`,
    `10% more expected shots on target goes with ${tenPercentMore(SHOTS.slice(1, 2))}.`,
    `10% more expected corners goes with ${tenPercentMore(SHOTS.slice(2))}.`,
    `10% more of all three at once goes with ${tenPercentMore(SHOTS)}.`,
    `Playing at home goes with ${change(Math.expm1(weights['at home']))}, on top of what the goals model counts.`,
    `40 weighted matches of a team’s own history instead of 10 goes with ${longHistory('log history')}.`,
    `40 weighted matches of its opponent’s history instead of 10 goes with ${longHistory('log opponent history')}.`,
  ]
}
