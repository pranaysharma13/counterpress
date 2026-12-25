// Wording for the probability panel. Kept out of the components so they only export components.
import type { MatchProbability, ProbabilityBlock, SourceChoice } from '../../api'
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
    return `${leagueName(m.model.league)} goals model: fitted ${day(m.model.fitted_at)}, results to ${day(m.model.data_through)}`
  }
  return 'No probabilities'
}

/** One line per match without a source, e.g. "Reds vs Blues has kicked off: ..." */
export function missingLines(block: ProbabilityBlock): string[] {
  const started = new Set(block.matches.filter((m) => m.kickoff_status === 'started').map((m) => m.match_id))
  return block.missing.map((m) => (started.has(m.match_id) ? `${m.label} ${m.reason}.` : `${m.label}: ${m.reason}.`))
}
