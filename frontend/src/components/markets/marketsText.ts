// Wording for the Markets tab. Kept out of the components so they only export components.
import type { MarketKind } from '../../api'

export const KIND_TITLES: Record<MarketKind, string> = {
  match_result: 'Match result',
  over_under: 'Over/under goals',
  handicap: 'Asian handicap',
  btts: 'Both teams to score',
}

/** e.g. 0.75 -> "45 min ago", 5.2 -> "5.2 h ago", 76 -> "3 days ago" */
export function hoursAgo(hours: number | null): string {
  if (hours === null) return 'time unknown'
  if (hours < 1) return `${Math.max(0, Math.round(hours * 60))} min ago`
  if (hours < 48) return `${hours.toFixed(1)} h ago`
  return `${Math.round(hours / 24)} days ago`
}

/** e.g. "fetched 3 min ago" from an ISO time and the current time in ms. */
export function fetchedAgo(iso: string, nowMs: number): string {
  const minutes = Math.max(0, (nowMs - Date.parse(iso)) / 60000)
  if (minutes < 1) return 'fetched just now'
  return `fetched ${hoursAgo(minutes / 60)}`
}

/** Edge as a signed percentage, e.g. 0.0321 -> "+3.21%". */
export function edgeText(edge: number): string {
  const pct = (edge * 100).toFixed(2)
  return edge > 0 ? `+${pct}%` : `${pct}%`
}

export function edgeClass(edge: number | null): string {
  if (edge === null || Math.abs(edge) < 0.00005) return ''
  return edge > 0 ? 'positive' : 'negative'
}

export function shortDate(iso: string): string {
  return new Date(iso).toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })
}
