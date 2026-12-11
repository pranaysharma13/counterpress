// How legs are described in the UI, and the defaults used when building one.
import type { Leg, LegResult, Market } from './api'

export const MARKET_LABELS: Record<Market, string> = {
  match_result: 'Match result',
  over_under: 'Over/under goals',
  btts: 'Both teams to score',
  correct_score: 'Correct score',
  handicap: 'Handicap (incl. Asian)',
  custom: 'Custom yes/no',
}

export const MARKETS = Object.keys(MARKET_LABELS) as Market[]

/** Starting selection and line when you switch a leg to a market. */
export const MARKET_DEFAULTS: Record<Market, { selection: string; line: string }> = {
  match_result: { selection: 'home', line: '' },
  over_under: { selection: 'over', line: '2.5' },
  btts: { selection: 'yes', line: '' },
  correct_score: { selection: '1-0', line: '' },
  handicap: { selection: 'home', line: '-0.5' },
  custom: { selection: 'yes', line: '' },
}

export const MARKETS_WITH_LINE: Market[] = ['over_under', 'handicap']

export const RESULT_LABELS: Record<LegResult, string> = {
  win: 'Won',
  lose: 'Lost',
  push: 'Push',
  half_win: 'Half won',
  half_lose: 'Half lost',
}

export function signedLine(line: number): string {
  return line > 0 ? `+${line}` : String(line)
}

type LegLike = Pick<Leg, 'market' | 'selection' | 'line' | 'description' | 'home_team' | 'away_team'>

/** e.g. "Arsenal to win", "Over 2.5 goals", "Chelsea -0.25", "Next corner: Arsenal — Yes" */
export function describeLeg(leg: LegLike): string {
  const team = (side: string) => (side === 'home' ? leg.home_team : leg.away_team)
  const yesNo = leg.selection === 'yes' ? 'Yes' : 'No'

  switch (leg.market) {
    case 'match_result':
      return leg.selection === 'draw' ? 'Draw' : `${team(leg.selection)} to win`
    case 'over_under':
      return `${leg.selection === 'over' ? 'Over' : 'Under'} ${leg.line} goals`
    case 'btts':
      return `Both teams to score: ${yesNo}`
    case 'correct_score':
      return `Correct score ${leg.selection}`
    case 'handicap':
      return `${team(leg.selection)} ${signedLine(leg.line ?? 0)} handicap`
    case 'custom':
      return `${leg.description} — ${yesNo}`
  }
}
