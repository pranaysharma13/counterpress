// Words for the Model Lab page. Every sentence is chosen by the numbers, so a bad result
// reads as a bad result.

import type {
  BacktestReport,
  CalibrationOutcome,
  CalibrationSeries,
  ExamResults,
  Forecast,
  GoalsCheck,
  Interval,
  ModelSettings,
  Scoreboard,
  SettingsComparison,
  TunedVersusToday,
  TuningResults,
} from '../../api'
import { percent } from '../../format'

export const FORECAST_NAMES: Record<Forecast, string> = {
  naive: 'Naive guess',
  model_today: 'Goals model (app’s settings)',
  model_tuned: 'Goals model (tuned)',
  pinnacle: 'Pinnacle closing odds',
  average: 'Market-average closing odds',
}

export const OUTCOME_NAMES: Record<CalibrationOutcome, string> = {
  home: 'Home win',
  draw: 'Draw',
  away: 'Away win',
  over: 'Over 2.5 goals',
}

const PROBLEMS: Record<string, string> = { missing: 'missing', unreadable: 'unreadable', margin: 'with an odd margin' }

/** "2223" -> "2022/23" */
export function seasonName(code: string): string {
  return `20${code.slice(0, 2)}/${code.slice(2)}`
}

export function seasonRange(codes: string[]): string {
  const first = seasonName(codes[0])
  return codes.length === 1 ? first : `${first} to ${seasonName(codes[codes.length - 1])}`
}

export function settingsText(s: ModelSettings): string {
  return `half-life ${Math.round(s.half_life_days)} days, prior SD ${s.prior_sd}`
}

/** A signed number with a real minus sign, e.g. "−0.0091". */
export function signed(n: number, digits = 4): string {
  const text = Math.abs(n).toFixed(digits)
  return Number(text) === 0 ? text : n < 0 ? `−${text}` : `+${text}`
}

/** "−0.0091 (−0.0128 to −0.0053)" */
export function intervalText(i: Interval, format: (n: number) => string = signed): string {
  if (i.value === null) return '–'
  return i.low === null || i.high === null ? format(i.value) : `${format(i.value)} (${format(i.low)} to ${format(i.high)})`
}

/** Which side of 0 the whole interval is on. 0 = it includes 0, so it could be chance. */
export function side(i: Interval): -1 | 0 | 1 {
  if (i.high !== null && i.high < 0) return -1
  if (i.low !== null && i.low > 0) return 1
  return 0
}

/** "5 left out: 3 with Pinnacle odds missing, 2 with no half-time score" */
export function droppedText(dropped: Record<string, number>): string {
  const reasons = Object.entries(dropped)
  if (reasons.length === 0) return 'None left out.'
  const total = reasons.reduce((sum, [, n]) => sum + n, 0)
  const parts = reasons.map(([reason, n]) => {
    if (reason === 'half_time_missing') return `${n} with no half-time score`
    const [source, problem] = reason.split('_')
    return `${n} with ${source === 'pinnacle' ? 'Pinnacle' : 'market-average'} odds ${PROBLEMS[problem] ?? problem}`
  })
  return `${total.toLocaleString()} left out: ${parts.join(', ')}.`
}

export function scoreboardSentence(board: Scoreboard, what: string): string {
  const reference = board.gap_reference
  if (board.count === 0 || !reference) return `No match had complete closing odds for ${what}, so there is nothing to compare.`
  const against = (versus: Forecast) =>
    board.differences.find((d) => d.forecast === 'model_today' && d.versus === versus)?.log_loss
  const naive = against('naive')
  const market = against(reference)
  if (!naive || !market) return ''
  const market_name = reference === 'pinnacle' ? 'Pinnacle’s closing odds' : 'the market-average closing odds'
  const first = {
    [-1]: `For ${what}, the app’s goals model predicts better than a naive guess`,
    [0]: `For ${what}, the app’s goals model isn’t clearly better than a naive guess`,
    [1]: `For ${what}, the app’s goals model predicts worse than a naive guess`,
  }[side(naive)]
  const second = {
    [-1]: `better than ${market_name}, which is surprising enough to double-check`,
    [0]: `not clearly different from ${market_name}`,
    [1]: `worse than ${market_name}`,
  }[side(market)]
  const gap = board.rows.find((r) => r.forecast === 'model_today')?.gap_closed?.value
  return `${first}, and ${second}.${gap == null ? '' : ` It closes ${percent(gap, 0)} of the gap between the two.`}`
}

export function calibrationSentence(series: CalibrationSeries): string {
  const good = series.bins.filter((b) => b.low <= b.predicted && b.predicted <= b.high).length
  const total = series.bins.length
  // About 1 interval in 20 misses by chance alone, so 1 miss in 10 is normal.
  const verdict = good >= total - 1 ? 'so its chances can be taken at face value' : good >= total - 3 ? 'so its chances are roughly right' : 'so its chances are off'
  return `${FORECAST_NAMES[series.forecast]}, ${OUTCOME_NAMES[series.outcome].toLowerCase()}: in ${good} of ${total} groups, what happened fits the chance given, ${verdict}.`
}

export function leadersSentence(report: BacktestReport): string {
  const row = report.half_time.leaders.find((l) => l.forecast === 'model_today')
  if (!row || row.won.value === null) return 'No team led at half-time in a match that could be compared.'
  const numbers = `it gave them ${percent(row.predicted, 1)} on average and they won ${percent(row.won.value, 1)}`
  return {
    [-1]: `The model underrates teams that lead at half-time: ${numbers}.`,
    [0]: `The model rates teams that lead at half-time about right: ${numbers}.`,
    [1]: `The model overrates teams that lead at half-time: ${numbers}.`,
  }[side(row.difference)]
}

export function confidenceSentence(report: BacktestReport): string {
  const low = report.confidence.find((c) => c.forecast === 'model_today')?.groups.find((g) => g.group === 'low')
  if (!low) return 'No team was under the 20-match limit.'
  const { scored, conceded } = low.goals
  const words = { [-1]: 'too few goals', [0]: 'about the right number of goals', [1]: 'too many goals' }
  const numbers = (g: GoalsCheck) => `${g.predicted.toFixed(2)} predicted, ${g.actual.toFixed(2)} actual`
  return (
    `For low-confidence teams, the model expects ${words[side(scored.difference)]} scored (${numbers(scored)} per match) ` +
    `and ${words[side(conceded.difference)]} conceded (${numbers(conceded)}).`
  )
}

export const VERDICTS: Record<SettingsComparison['verdict'], string> = {
  better: 'clearly better',
  worse: 'clearly worse',
  no_clear_difference: 'no clear difference',
}

/** `decision` is null for the newer seasons: they are shown, but only the exam decides. */
export function decisionSentence(t: TunedVersusToday | null, decision: ExamResults['decision']): string {
  if (!t) return 'Tuning picked the app’s current settings, so there is nothing to compare.'
  const found = `Tuned settings on match results: ${VERDICTS[t.result.verdict]}. On over/under 2.5: ${VERDICTS[t.over_under.verdict]}.`
  if (decision === null) return `${found} These newer seasons don’t decide anything; only the exam does.`
  return `${decision === 'switch' ? 'Switch to the tuned settings.' : 'Keep the app’s settings.'} ${found}`
}

export function tuningSentence(t: TuningResults): string {
  if (t.picked_today) return `The app’s current settings (${settingsText(t.today)}) scored best of the ${t.grid.length} tried.`
  return `Best of the ${t.grid.length} tried: ${settingsText(t.best)}. The app uses ${settingsText(t.today)}.`
}

export function edgeWarning(t: TuningResults): string | null {
  if (t.on_edge.length === 0) return null
  const names = t.on_edge.map((e) => (e === 'half_life' ? 'half-life' : 'prior SD')).join(' and the ')
  return `The best ${names} ${t.on_edge.length > 1 ? 'are' : 'is'} on the edge of the grid, so an even better value may lie outside it.`
}
