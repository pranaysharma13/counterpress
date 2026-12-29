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
  oddspapi_fixture_id: string | null // linked on the Markets tab
  kickoff: string | null // the linked fixture's, if known
  has_live_score: boolean // one was entered; it only counts once a known kick-off has passed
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

// --- Exposure ------------------------------------------------------------------

export interface ExposureLeg {
  id: number
  match_id: number
  match_label: string
  home_team: string
  away_team: string
  market: Market
  selection: string
  line: number | null
  description: string | null
}

export interface ExposureBet {
  id: number
  stake: number
  legs: ExposureLeg[]
}

/** A group of scores that settle every open leg on the match the same way. */
export interface MatchScenario {
  leg_results: Record<string, LegResult> // leg id (as a string, it's a JSON key) -> result
  score_count: number
  example_scores: [number, number][]
}

export interface UncertainMatch {
  match_id: number
  label: string
  leg_ids: number[]
  scenarios: MatchScenario[]
}

export interface CustomEvent {
  key: string
  match_id: number
  match_label: string
  description: string
  leg_ids: number[]
}

export interface Scenario {
  match_scenarios: number[] // index into matches[i].scenarios
  events: YesNo[] // one per event, same order as Exposure.events
  bet_profits: number[] // one per bet, same order as Exposure.bets
  total: number
}

export interface Exposure {
  open_bet_count: number
  open_stake: number
  worst_case: number | null
  best_case: number | null
  scenario_count: number
  max_goals_per_team: number
  bets: ExposureBet[]
  matches: UncertainMatch[]
  events: CustomEvent[]
  scenarios: Scenario[] // worst first
  probability: ExposureProbability | null // null when there are no open bets
}

// --- Score probabilities ------------------------------------------------------------------

export type LivePhase = 'first_half' | 'half_time' | 'second_half'

export interface LiveScore {
  home_goals: number
  away_goals: number
  phase: LivePhase
  minute: number | null // on the clock: 45+2 -> 47; null at half-time
  added_time: number
  entered_at: string
  seconds_old: number
  freshness: 'fresh' | 'aging' | 'expired' // expired = too old for probabilities; the score still counts
  hide_after_minutes: number
  first_half_share: number
  share_left: number // share of the match's goals usually still to come
  home_multiplier: number // on the goals still to come, for who is ahead; 1 = no adjustment
  away_multiplier: number
}

export type SourceChoice = 'auto' | 'market' | 'model' | 'off'

export interface MatchProbability {
  match_id: number
  label: string
  home_team: string
  away_team: string
  choice: SourceChoice
  source: 'market' | 'model' | null
  reason: string | null // why there's no source
  warnings: string[]
  kickoff: string | null
  kickoff_status: 'upcoming' | 'started' | 'unknown_today'
  live: LiveScore | null // the live score in use
  expected_home_goals: number | null // whole match, as expected before kick-off
  expected_away_goals: number | null
  tail_mass: number | null // chance of more goals than the score table covers
  market: {
    fetched_at: string
    hours_old: number
    last_moved_hours: number | null
    total_line: number | null // over/under line used; null = 1X2 only
    fit_error: number
  } | null
  model: ModelDetails | null
  league: string | null // the saved league and teams, if any
  model_home_team: string | null
  model_away_team: string | null
}

export interface ModelDetails {
  league: string
  kind: 'shots' | 'goals' // goals = the fallback, and `fallback` says why
  fitted_at: string // the refit
  data_through: string
  low_confidence: string[]
  ratings_for: string | null // shots model only, like the next two
  trained_at: string | null
  trained_before: string | null // trained on matches before this day
  fallback: string | null
}

export interface EventProbability {
  key: string
  match_id: number
  match_label: string
  description: string
  probability: number
  is_default: boolean // still the 50% default
  warning: string | null
}

export interface ProbabilityBlock {
  available: boolean
  missing: { match_id: number; label: string; reason: string }[]
  matches: MatchProbability[]
  events: EventProbability[]
  scenario_probabilities: number[] | null // same order as the scenarios
  in_play: boolean // at least one match uses a live score
  adjusted_for_lead: boolean // ... and its numbers are adjusted for who is ahead
  refresh_in_seconds: number | null // ask again then: a score gets too old, or a match kicks off
}

/** One slice of the P/L axis. No slice crosses $0; low === high is breaking even exactly. */
export interface DistributionBar {
  low: number
  high: number
  probability: number
  min_total: number | null // the actual totals inside it; null = empty
  max_total: number | null
}

export interface ExposureProbability extends ProbabilityBlock {
  expected: number | null
  chance_up: number | null
  loss_threshold: number
  chance_lose_more: number | null
  distribution: DistributionBar[]
}

export interface HedgeProbability extends ProbabilityBlock {
  expected_before: number | null
  expected_after: number | null
  average_cost: number | null // before - after; negative = the hedge gains on average
}

export interface GoalModel {
  league: string
  name: string
  season: string
  fitted_at: string
  data_through: string
  match_count: number
  teams: { name: string; low_confidence: boolean }[] // current season only
  ratings_for: string | null // the day the shots model's ratings are for
  fallback: string | null // why this league uses the goals model instead of the shots model
}

export interface Training {
  trained_at: string
  trained_before: string // on matches before this day
  match_count: number
  last_match: string
  new_matches: number // above 0: training again is due
}

export interface GoalModels {
  models: GoalModel[]
  training: Training | null // null: never trained
  not_fitted: string[]
  min_weighted_matches: number
}

export interface ModelSuggestion {
  league: string
  home_team: string
  away_team: string
}

// --- Hedge optimizer --------------------------------------------------------------

export type HedgeMode = 'protect' | 'floor'

export interface HedgeIn {
  mode: HedgeMode
  budget: number | null // "protect" only
  floor: number | null // "floor" only
  candidates: LegIn[]
}

export interface HedgeCandidate {
  leg_id: number // negative; match scenarios refer to candidates by this id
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
  stake: number // recommended stake; 0 = not needed
}

export interface HedgeScenario {
  match_scenarios: number[]
  events: YesNo[]
  bet_profits: number[] // one per open bet, same order as HedgeResult.bets
  before: number
  hedge_profits: number[] // one per candidate, same order as HedgeResult.candidates
  hedges: number
  after: number
  binding: boolean // at the new worst case
}

export interface HedgeResult {
  mode: HedgeMode
  floor_met: boolean
  open_bet_count: number
  open_stake: number
  scenario_count: number
  max_goals_per_team: number
  worst_before: number
  best_before: number
  worst_after: number
  best_after: number
  total_hedge_stake: number
  candidates: HedgeCandidate[]
  bets: ExposureBet[]
  matches: UncertainMatch[]
  events: CustomEvent[]
  scenarios: HedgeScenario[] // worst "after" first
  probability: HedgeProbability
}

// --- Markets (OddsPapi pre-match prices, fetched by the backend) ----------------------

export interface MarketsQuota {
  limit: number
  used: number
  remaining: number
  reserve: number // Counterpress won't spend the last `reserve` requests
  resets_at: string
}

export interface MarketsStatus {
  configured: boolean
  setup_hint: string | null
  quota: MarketsQuota | null
  error: string | null
}

export interface BookmakerChoice {
  available: string[] | null // null when OddsPapi isn't configured or reachable
  selected: string[]
  error: string | null
}

export interface OddsPapiFixture {
  fixture_id: string
  home: string | null
  away: string | null
  tournament: string | null
  category: string | null
  start_time: string | null
  status: string | null
  has_odds: boolean
  has_pinnacle: boolean
}

export interface FixtureList {
  match_id: number
  date_from: string
  date_to: string
  fetched_at: string
  from_cache: boolean
  fixtures: OddsPapiFixture[]
}

export interface PriceQuote {
  bookmaker: string
  price: number
  changed_at: string | null
  hours_since_change: number | null
  stale: boolean // hasn't moved in over 24 h: flagged, not hidden
}

export type MarketKind = 'match_result' | 'over_under' | 'handicap' | 'btts'

export interface MarketOutcome {
  selection: string
  line: number | null // as the selected side sees it
  best: PriceQuote | null // best among YOUR bookmakers
  pinnacle: PriceQuote | null
  fair_prob: number | null
  fair_price: number | null
  edge: number | null // best price x fair probability - 1
}

export interface MarketTable {
  market_id: number
  kind: MarketKind
  line: number | null // goals line, or the HOME handicap
  outcomes: MarketOutcome[]
}

export interface LegEdge {
  leg_id: number
  bet_id: number
  in_parlay: boolean
  market: Market
  selection: string
  line: number | null
  odds_decimal: number
  found: boolean
  fair_price: number | null
  edge: number | null // your odds x fair probability - 1
  best: PriceQuote | null
}

export interface MarketOdds {
  match_id: number
  fixture_id: string
  fetched_at: string
  minutes_old: number
  from_cache: boolean
  requested_bookmakers: string[]
  my_bookmakers: string[]
  markets: MarketTable[]
  your_legs: LegEdge[]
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

// --- Model Lab (saved backtest results) -----------------------------------------

export interface Interval {
  value: number | null
  low: number | null // null = too few weeks to give a 95% range
  high: number | null
}

/** "today" in the names below means the original settings: what the app used when the backtest was built. */
export type Forecast = 'naive' | 'model_today' | 'model_tuned' | 'pinnacle' | 'average'

export interface Scoreboard {
  count: number
  dropped: Record<string, number> // reason -> matches, e.g. { pinnacle_missing: 5 }
  rows: { forecast: Forecast; log_loss: number; brier: number; gap_closed: Interval | null }[]
  differences: { forecast: Forecast; versus: Forecast; log_loss: Interval; brier: Interval }[]
  gap_reference?: Forecast // missing when no match could be compared
}

export interface CalibrationBin {
  count: number
  predicted: number
  observed: number
  low: number
  high: number
}

export type CalibrationOutcome = 'home' | 'draw' | 'away' | 'over'

export interface CalibrationSeries {
  forecast: Forecast
  outcome: CalibrationOutcome
  bins: CalibrationBin[]
}

export interface HalfTimeBoard extends Scoreboard {
  leaders: { forecast: Forecast; count: number; predicted: number; won: Interval; difference: Interval }[]
  without_total: Record<string, number>
}

export interface GoalsCheck {
  predicted: number
  actual: number
  difference: Interval
}

export interface ConfidenceGroup {
  group: 'low' | 'enough'
  matches: number
  team_matches: number
  log_loss: number
  naive_log_loss: number
  versus_naive: Interval
  goals: { scored: GoalsCheck; conceded: GoalsCheck }
}

export interface BacktestReport {
  seasons: string[] // e.g. ["2223", "2324", "2425"]
  matches: number
  last_match: string
  new_team_matches: number
  result: Scoreboard
  over_under: Scoreboard
  calibration: CalibrationSeries[]
  half_time: HalfTimeBoard
  confidence: { forecast: Forecast; groups: ConfidenceGroup[] }[]
}

export interface ModelSettings {
  xi: number
  half_life_days: number
  prior_sd: number
}

export interface GridCell extends ModelSettings {
  log_loss: number
  versus_today: Interval
}

export interface SettingsComparison {
  today_log_loss: number
  tuned_log_loss: number
  log_loss: Interval // tuned minus original: below 0 = tuned is better
  brier: Interval
  verdict: 'better' | 'worse' | 'no_clear_difference'
}

export interface TunedVersusToday {
  count: number
  result: SettingsComparison
  over_under: SettingsComparison
}

export interface CodeVersion {
  commit: string | null
  uncommitted_changes: boolean | null
}

export interface TuningResults {
  ran_at: string
  code: CodeVersion
  today: ModelSettings
  best: ModelSettings
  picked_today: boolean
  on_edge: ('half_life' | 'prior_sd')[]
  count: number
  grid: GridCell[]
  report: BacktestReport
}

/** Half-time forecasts without and with the adjustment for who is ahead, on the same matches. */
export interface InPlayComparison {
  count: number
  dropped: Record<string, number>
  rows: {
    forecast: Forecast
    log_loss_without: number
    log_loss_with: number
    log_loss: Interval // with minus without: below 0 = better with it
    verdict: SettingsComparison['verdict']
    leaders: {
      count: number
      won: Interval
      without: { predicted: number; difference: Interval }
      with: { predicted: number; difference: Interval }
      closer: boolean // is the average chance closer to the share that won?
    } | null // null = no team led at half-time
  }[]
}

export interface InPlayDecision {
  decision: 'turn_on' | 'keep_off'
  voters: Forecast[] // all of them have to pass
  passed: Partial<Record<Forecast, boolean>>
}

export interface ExamPart {
  tuned_versus_today: TunedVersusToday | null // null = tuning picked the original settings
  in_play?: InPlayComparison // missing in results from before the adjustment existed
  report: BacktestReport
}

export interface ExamResults extends ExamPart {
  today: ModelSettings
  tuned: ModelSettings
  decision: 'switch' | 'keep' | null // on the exam seasons only; null = nothing to compare
  in_play_decision?: InPlayDecision // on the exam seasons only
  extra: ExamPart | null
}

export interface ExamRun {
  started_at: string
  finished_at: string | null // null = stopped before the end
  settings: { today: ModelSettings; tuned: ModelSettings }
  different_settings: boolean
  code: CodeVersion
}

export interface ModelLab {
  tuning: TuningResults | null
  exam: ExamResults | null
  exam_runs: ExamRun[]
  app_settings: ModelSettings // what the app uses now
}

// --- Model Lab (the machine-learning model) ------------------------------------------

export type MlKind = 'regression' | 'no_shots' | 'boosting'
export type MlForecast = MlKind | 'goals_model' | 'pinnacle' | 'average'
export type MlMarket = 'result' | 'over_under'

export interface MlDifference {
  forecast: MlForecast
  versus: MlForecast
  log_loss: Interval // first minus second: below 0 = the first is better
  verdict: SettingsComparison['verdict']
}

/** Per market, every forecast on the same matches. */
export type MlComparison = Record<
  MlMarket,
  {
    count: number
    dropped: Record<string, number>
    log_loss: Partial<Record<MlForecast, number>> // empty if no match counts
    differences: MlDifference[]
  }
>

export interface MlCandidate {
  kind: MlKind
  half_life: number | null // settings that don't apply to a kind are null
  alpha: number | null
  trees: number | null
  leaves: number | null
}

export interface MlChoice {
  ran_at: string
  chosen: MlCandidate
  no_shots: MlCandidate
  seasons: string[]
  count: number
  candidates: (MlCandidate & { result: number; over_under: number; total: number; best_of_kind: boolean })[]
  boosting_versus_regression: Interval
  on_edge: Partial<Record<MlKind, ('half_life' | 'alpha' | 'trees')[]>>
  comparison: MlComparison
  weights: Record<string, number> // the regression with shots, per unit of each input
}

export interface MlTestPart {
  every_match: MlComparison // no odds needed; the conclusion comes from this one
  with_odds: MlComparison // only matches with complete market-average odds
}

export interface MlTest extends MlTestPart {
  chosen: MlCandidate
  last_match: string
  decision: 'switch' | 'keep'
  seasons: Record<string, MlTestPart>
}

export interface MlTestRun {
  started_at: string
  finished_at: string | null // null = stopped before the end
  settings: { chosen: MlCandidate }
  different_settings: boolean
  different_matches: boolean
  scope: { seasons: string[]; last_match: string }
  code: CodeVersion
}

export interface MlResults {
  choice: MlChoice | null
  test: MlTest | null
  test_runs: MlTestRun[]
}
