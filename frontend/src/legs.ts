// How legs are described in the UI, and the defaults used when building one.
import type { Leg, LegIn, LegResult, Market, OddsInputValue } from './api'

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

// --- Legs being typed (Bet Slip form and hedge candidates) ----------------------------------

/** A leg while it's being typed. Everything is a string until we submit. */
export interface LegDraft {
  key: string
  matchId: string
  market: Market
  selection: string
  line: string
  description: string
  odds: OddsInputValue
}

export function newLegDraft(matchId: string): LegDraft {
  return {
    key: crypto.randomUUID(),
    matchId,
    market: 'match_result',
    ...MARKET_DEFAULTS.match_result,
    description: '',
    odds: { value: '', format: 'american' },
  }
}

/** Turn a typed leg into the request shape, or return an error message (prefixed, e.g. "Leg 2: "). */
export function draftToLegIn(d: LegDraft, prefix: string): LegIn | string {
  if (!d.matchId) return `${prefix}pick a match.`
  if (!d.odds.value.trim()) return `${prefix}enter the odds.`

  let line: number | null = null
  if (MARKETS_WITH_LINE.includes(d.market)) {
    line = Number(d.line)
    if (d.line.trim() === '' || !Number.isFinite(line)) return `${prefix}the line must be a number (e.g. 2.5).`
  }
  return {
    match_id: Number(d.matchId),
    market: d.market,
    selection: d.selection,
    line,
    description: d.market === 'custom' ? d.description : null,
    odds: d.odds,
  }
}

// --- "Use as hedge candidate" (Markets tab -> Hedge tab) -------------------------------------

/** What the Markets tab passes to the Hedge tab (as router state) to pre-fill a candidate. */
export interface HedgePrefill {
  matchId: number
  market: Market
  selection: string
  line: number | null
  decimalOdds: number
  bookmaker: string
}

/** Router state can be anything (e.g. after a reload), so check its shape before trusting it. */
export function readHedgePrefill(state: unknown): HedgePrefill | null {
  if (state === null || typeof state !== 'object' || !('hedgePrefill' in state)) return null
  const p = state.hedgePrefill as Partial<HedgePrefill> | null
  if (
    !p ||
    typeof p.matchId !== 'number' ||
    typeof p.market !== 'string' ||
    !MARKETS.includes(p.market) ||
    typeof p.selection !== 'string' ||
    typeof p.decimalOdds !== 'number' ||
    typeof p.bookmaker !== 'string'
  ) {
    return null
  }
  return {
    matchId: p.matchId,
    market: p.market,
    selection: p.selection,
    line: typeof p.line === 'number' ? p.line : null,
    decimalOdds: p.decimalOdds,
    bookmaker: p.bookmaker,
  }
}

export function draftFromPrefill(p: HedgePrefill): LegDraft {
  return {
    ...newLegDraft(String(p.matchId)),
    market: p.market,
    selection: p.selection,
    line: p.line === null ? '' : String(p.line),
    odds: { value: String(p.decimalOdds), format: 'decimal' },
  }
}
