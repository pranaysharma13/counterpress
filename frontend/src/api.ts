// Types that mirror the FastAPI responses, plus fetch helpers.
// The browser only talks to our own backend (/api/...), never to outside services.

export type OddsFormat = 'american' | 'decimal' | 'fractional'

export interface OddsInputValue {
  value: string
  format: OddsFormat
}

export interface OddsView {
  decimal: number
  american: string
  fractional: string
  implied_probability: number
}

export interface MarketResponse {
  overround: number
  outcomes: OddsView[]
  fair_probabilities: number[]
  fair_decimal_odds: number[]
}

export interface HedgeView {
  hedge_stake: number
  profit_if_original_wins: number
  profit_if_hedge_wins: number
  total_staked: number
  worst_case: number
}

export interface HedgeResponse {
  original_decimal: number
  hedge_decimal: number
  full: HedgeView
  partial: HedgeView | null
  for_floor: HedgeView | null
}

// --- Bet Slip ---------------------------------------------------------------

export type Market = 'match_result' | 'over_under' | 'btts' | 'correct_score' | 'handicap' | 'custom'
export type LegResult = 'win' | 'lose' | 'push' | 'half_win' | 'half_lose'
export type YesNo = 'yes' | 'no'

export interface Match {
  id: number
  home_team: string
  away_team: string
  label: string
  match_date: string // YYYY-MM-DD
  home_goals: number | null
  away_goals: number | null
  leg_count: number
}

export interface Leg {
  id: number
  match_id: number
  match_label: string
  home_team: string
  away_team: string
  market: Market
  selection: string
  line: number | null
  description: string | null
  odds_input: string
  odds_format: OddsFormat
  odds_decimal: number
  custom_result: YesNo | null
  result: LegResult | null
}

export interface Bet {
  id: number
  stake: number
  bookmaker: string | null
  note: string | null
  created_at: string
  combined_odds: number
  potential_return: number
  status: 'open' | 'settled'
  payout: number | null
  profit: number | null
  legs: Leg[]
}

export interface LegIn {
  match_id: number
  market: Market
  selection: string
  line: number | null
  description: string | null
  odds: OddsInputValue
}

export interface BetIn {
  stake: number
  bookmaker: string | null
  note: string | null
  legs: LegIn[]
}

// --- Fetch helpers --------------------------------------------------------------

/** GET when `body` is undefined, otherwise POST it as JSON. Throws an Error with a readable message. */
export async function apiRequest<T>(path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  return apiCall<T>(body === undefined ? 'GET' : 'POST', path, body, signal)
}

/** Any HTTP method. Returns undefined for "204 No Content" responses (e.g. DELETE). */
export async function apiCall<T>(
  method: 'GET' | 'POST' | 'PUT' | 'DELETE',
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const init: RequestInit = { method, signal }
  if (body !== undefined) {
    init.headers = { 'Content-Type': 'application/json' }
    init.body = JSON.stringify(body)
  }

  const res = await fetch(path, init)
  if (!res.ok) {
    throw new Error(await errorMessage(res))
  }
  if (res.status === 204) {
    return undefined as T
  }
  return (await res.json()) as T
}

async function errorMessage(res: Response): Promise<string> {
  try {
    const data: unknown = await res.json()
    if (data !== null && typeof data === 'object' && 'detail' in data) {
      const detail = data.detail
      // Our own errors: { detail: "American odds must be ..." }
      if (typeof detail === 'string') return detail
      // FastAPI validation errors: { detail: [{ msg: "...", ... }, ...] }
      if (Array.isArray(detail)) {
        return detail
          .map((d: unknown) =>
            d !== null && typeof d === 'object' && 'msg' in d ? String(d.msg) : 'Invalid input',
          )
          .join('; ')
      }
    }
  } catch {
    // The body wasn't JSON. Fall through to the generic message.
  }
  if (res.status >= 500) {
    return `Server error (${res.status}). Is the backend running on port 8000?`
  }
  return `Request failed (${res.status})`
}
