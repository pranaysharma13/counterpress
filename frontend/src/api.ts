// Types that mirror the FastAPI responses, plus one fetch helper.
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

/** GET when `body` is undefined, otherwise POST it as JSON. Throws an Error with a readable message. */
export async function apiRequest<T>(path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const init: RequestInit =
    body === undefined
      ? { signal }
      : {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
          signal,
        }

  const res = await fetch(path, init)
  if (!res.ok) {
    throw new Error(await errorMessage(res))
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
