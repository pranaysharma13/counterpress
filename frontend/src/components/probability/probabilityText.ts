// Wording for the probability panel. Kept out of the components so they only export components.
import type { GoalModel, MatchProbability, ProbabilityBlock, SourceChoice } from '../../api'
import { hoursAgo } from '../markets/marketsText'

export const CHOICE_LABELS: Record<SourceChoice, string> = {
  auto: 'Auto (market, then model)',
  market: 'Market only',
  model: 'Model only',
  off: 'Off',
}

/** "2026-12-21" or a full timestamp -> "Dec 21, 2026". Plain dates must not shift a day by time zone. */
export function day(iso: string): string {
  const options: Intl.DateTimeFormatOptions = { month: 'short', day: 'numeric', year: 'numeric' }
  return iso.length === 10
    ? new Date(`${iso}T00:00:00Z`).toLocaleDateString(undefined, { ...options, timeZone: 'UTC' })
    : new Date(iso).toLocaleDateString(undefined, options)
}

/** e.g. "Pinnacle odds: 1X2 and over/under 2.5, fetched 3.0 h ago, last moved 4.2 h ago" */
export function describeSource(m: MatchProbability, leagueName: (code: string) => string): string {
  if (m.market) {
    const used = m.market.total_line === null ? '1X2 only' : `1X2 and over/under ${m.market.total_line}`
    const moved = m.market.last_moved_hours === null ? '' : `, last moved ${hoursAgo(m.market.last_moved_hours)}`
    return `Pinnacle odds: ${used}, fetched ${hoursAgo(m.market.hours_old)}${moved}`
  }
  if (m.model) {
    const { league, trained_at, trained_before, ratings_for, fitted_at, data_through } = m.model
    if (trained_at && trained_before && ratings_for) {
      return (
        `${leagueName(league)} shots model: trained ${day(trained_at)} on matches before ${day(trained_before)}, ` +
        `ratings for ${day(ratings_for)}, results to ${day(data_through)}`
      )
    }
    return `${leagueName(league)} goals model: fitted ${day(fitted_at)}, results to ${day(data_through)}`
  }
  return 'No probabilities'
}

/** e.g. "Premier League: refitted Dec 28, 2026, ratings for Dec 28, 2026, results to Dec 27, 2026" */
export function describeFit(m: GoalModel): string {
  const ratings = m.fallback || !m.ratings_for ? '' : `, ratings for ${day(m.ratings_for)}`
  return `${m.name}: refitted ${day(m.fitted_at)}${ratings}, results to ${day(m.data_through)}`
}

/** One line per match without a source, e.g. "Reds vs Blues has kicked off: ..." */
export function missingLines(block: ProbabilityBlock): string[] {
  return block.missing.map((m) => (m.reason.startsWith('has ') ? `${m.label} ${m.reason}.` : `${m.label}: ${m.reason}.`))
}
