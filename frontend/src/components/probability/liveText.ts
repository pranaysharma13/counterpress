// Reading and writing match minutes. Kept out of the components so they only export components.
import type { LivePhase, LiveScore } from '../../api'
import { hoursAgo } from '../markets/marketsText'

export const PHASE_LABELS: Record<LivePhase, string> = {
  first_half: 'First half',
  half_time: 'Half-time',
  second_half: 'Second half',
}

const HALF_ENDS: Record<Exclude<LivePhase, 'half_time'>, number> = { first_half: 45, second_half: 90 }

/** Minutes on the clock -> what a scoreboard shows: 60 -> "60", 47 in the first half -> "45+2". */
export function minuteText(phase: LivePhase, minute: number | null): string {
  if (phase === 'half_time' || minute === null) return ''
  const end = HALF_ENDS[phase]
  return minute > end ? `${end}+${minute - end}` : String(minute)
}

/** What the user typed -> minutes on the clock, or an error message. */
export function parseMinute(phase: LivePhase, text: string): number | null | { error: string } {
  if (phase === 'half_time') return null
  const parts = /^(\d{1,3})(?:\s*\+\s*(\d{1,2}))?\s*['’′]?$/.exec(text.trim())
  if (!parts) return { error: 'Enter the minute, like 60, 45+2 or 90+3.' }
  const minute = Number(parts[1])
  if (parts[2] === undefined) return minute // the backend checks that it fits the half
  const end = HALF_ENDS[phase]
  if (minute !== end) return { error: `Added time in the ${PHASE_LABELS[phase].toLowerCase()} is written ${end}+…` }
  return minute + Number(parts[2])
}

/** "at 60'" or "at half-time" */
export function whenText(live: LiveScore): string {
  return live.phase === 'half_time' ? 'at half-time' : `at ${minuteText(live.phase, live.minute)}'`
}

/** "entered just now" or "entered 2 min ago" */
export function enteredAgo(iso: string, nowMs: number): string {
  const minutes = Math.floor(Math.max(0, nowMs - Date.parse(iso)) / 60_000)
  if (minutes < 1) return 'entered just now'
  return minutes < 60 ? `entered ${minutes} min ago` : `entered ${hoursAgo(minutes / 60)}`
}

/** What the numbers on the page describe: "in-play" as soon as one match uses a live score. */
export function stage(inPlay: boolean): 'in-play' | 'pre-match' {
  return inPlay ? 'in-play' : 'pre-match'
}
