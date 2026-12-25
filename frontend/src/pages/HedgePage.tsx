import { useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { Link, useLocation } from 'react-router'
import { apiCall } from '../api'
import type { Bet, BetIn, HedgeCandidate, HedgeIn, HedgeMode, HedgeProbability, HedgeResult, LegIn, Match, ProbabilityBlock } from '../api'
import LegEditor from '../components/betslip/LegEditor'
import HedgeScenarioTable from '../components/hedge/HedgeScenarioTable'
import LiveScores from '../components/probability/LiveScores'
import { stage } from '../components/probability/liveText'
import ProbabilityPanel from '../components/probability/ProbabilityPanel'
import { money, signedMoney } from '../format'
import { describeLeg, draftFromPrefill, draftToLegIn, newLegDraft, readHedgePrefill } from '../legs'
import type { LegDraft } from '../legs'
import { useRefreshWhenDue } from '../useRefreshWhenDue'
import { useResource } from '../useResource'

const MAX_CANDIDATES = 10

/** The result, plus the request exactly as sent (to record a hedge as a real bet, or run it again). */
interface Outcome {
  result: HedgeResult
  sent: HedgeIn
  run: number // counts optimizer runs, so each new result starts with fresh buttons
  recorded: boolean // a hedge from this result was added to the Bet Slip
  outdated: boolean // something changed since, but the result was kept because of `recorded`
}

function parseMoney(text: string): number | null {
  const n = Number(text)
  return text.trim() !== '' && Number.isFinite(n) ? n : null
}

export default function HedgePage() {
  const matches = useResource<Match[]>('/api/matches')
  // "Use as hedge candidate" on the Markets tab opens this page with a pre-filled candidate.
  const prefill = readHedgePrefill(useLocation().state)
  const [drafts, setDrafts] = useState<LegDraft[]>(() => [prefill ? draftFromPrefill(prefill) : newLegDraft('')])
  const [mode, setMode] = useState<HedgeMode>('protect')
  const [budgetText, setBudgetText] = useState('50')
  const [floorText, setFloorText] = useState('0')
  const [outcome, setOutcome] = useState<Outcome | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [running, setRunning] = useState(false)
  const latestRun = useRef(0)

  // You can only hedge on matches that haven't finished.
  const open = (matches.data ?? []).filter((m) => m.home_goals === null)
  const firstMatch = open[0] ? String(open[0].id) : ''
  // A draft can point at a match that isn't offered (e.g. before matches loaded): use the first one.
  const resolved = drafts.map((d) => (open.some((m) => String(m.id) === d.matchId) ? d : { ...d, matchId: firstMatch }))

  const updateDraft = (key: string, d: LegDraft) => setDrafts((list) => list.map((x) => (x.key === key ? d : x)))
  const removeDraft = (key: string) => setDrafts((list) => list.filter((x) => x.key !== key))
  const addDraft = () => setDrafts((list) => [...list, newLegDraft(resolved.at(-1)?.matchId ?? firstMatch)])

  // Before there's a result (or when a run fails), the panel still shows where probabilities come
  // from, so a live score can always be entered or corrected here.
  const candidateMatches = [...new Set(resolved.map((d) => d.matchId).filter(Boolean))].sort()
  const sources = useResource<ProbabilityBlock>(
    `/api/probability-sources?${candidateMatches.map((id) => `match_id=${id}`).join('&')}`,
  )
  const block = outcome && !outcome.outdated ? outcome.result.probability : sources.data

  async function submit(e: FormEvent) {
    e.preventDefault()
    const candidates: LegIn[] = []
    for (const [i, d] of resolved.entries()) {
      const leg = draftToLegIn(d, `Candidate ${i + 1}: `)
      if (typeof leg === 'string') return setError(leg)
      candidates.push(leg)
    }
    const budget = parseMoney(budgetText)
    const floor = parseMoney(floorText)
    if (mode === 'protect' && (budget === null || budget <= 0)) return setError('Budget must be a number above 0.')
    if (mode === 'floor' && floor === null) return setError('Enter the amount to guarantee (it can be negative).')

    const body: HedgeIn = {
      mode,
      budget: mode === 'protect' ? budget : null,
      floor: mode === 'floor' ? floor : null,
      candidates,
    }
    await run(body, true)
  }

  /** `asked` = the user pressed the button, so replace whatever is shown. */
  async function run(body: HedgeIn, asked = false) {
    const id = ++latestRun.current
    setError(null)
    setRunning(true)
    try {
      const result = await apiCall<HedgeResult>('POST', '/api/hedge-optimizer', body)
      if (id !== latestRun.current) return // a newer run has started
      setOutcome((prev) =>
        prev?.recorded && !asked
          ? { ...prev, outdated: true } // recorded while this was running
          : { result, sent: body, run: (prev?.run ?? 0) + 1, recorded: false, outdated: false },
      )
    } catch (err) {
      if (id !== latestRun.current) return
      setOutcome((prev) => (prev?.recorded && !asked ? { ...prev, outdated: true } : null))
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      if (id === latestRun.current) setRunning(false)
    }
  }

  /** Something the numbers depend on changed: a live score, a source, or an entry got too old. */
  function refresh() {
    sources.reload()
    if (outcome && !outcome.recorded) void run(outcome.sent)
    // Running again would swap "Added as bet #12" for a fresh button, and invite adding it twice.
    if (outcome?.recorded) setOutcome({ ...outcome, outdated: true })
  }
  useRefreshWhenDue(block, refresh)

  if (matches.error) return <p className="error banner">{matches.error}</p>
  if (!matches.data) return <p className="muted">Loading…</p>
  if (open.length === 0) {
    return (
      <p className="empty">
        No upcoming matches to hedge on. Add matches and bets on the <Link to="/bets">Bet Slip</Link>.
      </p>
    )
  }

  return (
    <>
      <section className="card wide">
        <h2>Hedge optimizer</h2>
        <p className="hint">
          List bets you could place now, at the odds on offer. The optimizer picks how much to put on each one,
          across every way your open bets can still turn out.
        </p>
        <p className="note">
          Hedging at bookmaker odds usually costs money on average. This buys certainty, not profit.
        </p>
        {block?.matches.some((m) => m.kickoff_status === 'started' && candidateMatches.includes(String(m.match_id))) && (
          <p className="note">
            One of these matches has kicked off. Type the odds on offer now: pre-match odds no longer exist, and using
            them would make a hedge look better than it is.
          </p>
        )}
        {prefill && (
          <p className="note good">
            Candidate 1 is pre-filled from the Markets tab at {prefill.bookmaker}&apos;s price ({prefill.decimalOdds}).
            Prices move: check it before you bet.
          </p>
        )}

        <form onSubmit={submit} className="hedge-form">
          {resolved.map((d, i) => (
            <LegEditor
              key={d.key}
              title="Candidate"
              index={i}
              draft={d}
              matches={open}
              canRemove={drafts.length > 1}
              onChange={(x) => updateDraft(d.key, x)}
              onRemove={() => removeDraft(d.key)}
            />
          ))}
          <div className="form-actions">
            <button type="button" className="secondary" onClick={addDraft} disabled={drafts.length >= MAX_CANDIDATES}>
              + Add candidate
            </button>
          </div>

          <fieldset className="mode-picker">
            <legend className="label">Goal</legend>
            <label className="mode-option">
              <input type="radio" name="mode" checked={mode === 'protect'} onChange={() => setMode('protect')} />
              <span>
                <strong>Protect me</strong>: make the worst case as good as possible, spending at most
              </span>
              <input
                aria-label="Budget in dollars"
                inputMode="decimal"
                className="money-input"
                value={budgetText}
                disabled={mode !== 'protect'}
                onChange={(e) => setBudgetText(e.target.value)}
              />
              <span>on hedges.</span>
            </label>
            <label className="mode-option">
              <input type="radio" name="mode" checked={mode === 'floor'} onChange={() => setMode('floor')} />
              <span>
                <strong>Guarantee at least</strong>
              </span>
              <input
                aria-label="Amount to guarantee in dollars"
                inputMode="decimal"
                className="money-input"
                value={floorText}
                disabled={mode !== 'floor'}
                onChange={(e) => setFloorText(e.target.value)}
              />
              <span>whatever happens, as cheaply as possible (negative = cap my loss).</span>
            </label>
          </fieldset>

          <div className="form-actions">
            <span className="spacer" />
            <button type="submit" className="primary" disabled={running}>
              {running ? 'Optimizing…' : 'Find the best hedge'}
            </button>
          </div>
          {error && <p className="error">{error}</p>}
        </form>
      </section>

      {outcome && (
        <Results
          key={outcome.run}
          outcome={outcome}
          onRecord={() => setOutcome((prev) => prev && { ...prev, recorded: true })}
        />
      )}
      {/* Outside Results, so an open form survives the re-run it causes. */}
      {sources.error && !block && <p className="error banner">{sources.error}</p>}
      {block && (block.matches.length > 0 || block.events.length > 0) && (
        <ProbabilityPanel block={block} onChanged={refresh} />
      )}
    </>
  )
}

/** The same result without its probabilities, once they no longer hold. */
function withoutProbabilities(result: HedgeResult): HedgeResult {
  const hidden = { scenario_probabilities: null, expected_before: null, expected_after: null, average_cost: null }
  return { ...result, probability: { ...result.probability, ...hidden } }
}

function Results({ outcome, onRecord }: { outcome: Outcome; onRecord: () => void }) {
  const { sent, outdated } = outcome
  const result = outdated ? withoutProbabilities(outcome.result) : outcome.result
  const used = result.candidates.map((c, j) => ({ c, j })).filter(({ c }) => c.stake > 0)
  const unused = result.candidates.filter((c) => c.stake === 0)

  return (
    <>
      <section className="card wide results-card">
        <h2>Recommended hedges</h2>
        {outdated && (
          <p className="note bad">
            This result is out of date: a score, a source or the time has changed since. It stays here because
            you&apos;ve recorded a hedge from it. Run the optimizer again for new numbers that include that hedge.
          </p>
        )}
        {!result.floor_met && (
          <p className="note bad">
            Rounding the stakes to whole cents leaves the worst case at {signedMoney(result.worst_after)}, just under the
            amount you asked for. These are the real numbers.
          </p>
        )}
        {used.length === 0 ? (
          <p className="empty">No hedge needed: your bets already do at least as well as any hedge could.</p>
        ) : (
          <ul className="hedge-list">
            {used.map(({ c, j }) => (
              <HedgeRow key={c.leg_id} candidate={c} legIn={sent.candidates[j]} onRecord={onRecord} />
            ))}
          </ul>
        )}
        {unused.length > 0 && (
          <p className="muted">Not needed: {unused.map((c) => `${describeLeg(c)} (${c.match_label})`).join(', ')}.</p>
        )}
      </section>

      <dl className="tiles">
        <BeforeAfterTile label="Worst case" before={result.worst_before} after={result.worst_after} />
        <BeforeAfterTile label="Best case" before={result.best_before} after={result.best_after} />
        <div className="tile">
          <dt>Total hedge stake</dt>
          <dd>{money(result.total_hedge_stake)}</dd>
          <dd className="tile-sub">on top of {money(result.open_stake)} already staked</dd>
        </div>
        <div className="tile">
          <dt>Scenarios</dt>
          <dd>{result.scenario_count.toLocaleString()}</dd>
          <dd className="tile-sub">highlighted rows are at the new worst case</dd>
        </div>
      </dl>

      {!outdated && <LiveScores block={result.probability} />}

      <ExpectedTiles p={result.probability} />

      <section className="card wide exposure-card">
        <h2>Before and after, in every scenario</h2>
        <p className="hint">
          Worst outcome first. Click ▸ to see each bet&apos;s and each hedge&apos;s profit in that scenario.
        </p>
        <HedgeScenarioTable result={result} />
        <p className="footnote">Scores above {result.max_goals_per_team} goals per team are ignored.</p>
      </section>
    </>
  )
}

/** What the hedge costs on average. Nothing when a match has no probabilities (the panel says why). */
function ExpectedTiles({ p }: { p: HedgeProbability }) {
  if (p.expected_before === null || p.expected_after === null || p.average_cost === null) return null
  const cost = p.average_cost
  return (
    <dl className="tiles two">
      <BeforeAfterTile label={`Expected P/L (${stage(p.in_play)})`} before={p.expected_before} after={p.expected_after} />
      <div className="tile">
        <dt>Price of certainty ({stage(p.in_play)})</dt>
        <dd>{money(Math.abs(cost))}</dd>
        <dd className="tile-sub">
          {cost > 0 && `this hedge costs ${money(cost)} on average`}
          {cost < 0 && `this hedge gains ${money(-cost)} on average, according to these probabilities`}
          {cost === 0 && 'this hedge costs nothing on average'}
        </dd>
      </div>
    </dl>
  )
}

function BeforeAfterTile({ label, before, after }: { label: string; before: number; after: number }) {
  return (
    <div className="tile">
      <dt>{label}</dt>
      <dd className={after < 0 ? 'negative' : after > 0 ? 'positive' : ''}>{signedMoney(after)}</dd>
      <dd className="tile-sub">before hedging: {signedMoney(before)}</dd>
    </div>
  )
}

/** One recommended hedge, with "Add to Bet Slip" (records it as a real single bet). */
function HedgeRow({ candidate, legIn, onRecord }: { candidate: HedgeCandidate; legIn: LegIn; onRecord: () => void }) {
  const [step, setStep] = useState<'idle' | 'confirm' | 'saving'>('idle')
  const [added, setAdded] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)

  async function add() {
    setStep('saving')
    setError(null)
    onRecord() // before the request, so an automatic refresh can't replace this row while it's saving
    const body: BetIn = { stake: candidate.stake, bookmaker: null, note: 'Hedge from the optimizer', legs: [legIn] }
    try {
      const bet = await apiCall<Bet>('POST', '/api/bets', body)
      setAdded(bet.id)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setStep('idle')
    }
  }

  return (
    <li>
      <div className="leg-main">
        <span className="muted">{candidate.match_label}</span>
        <span>
          {describeLeg(candidate)} <span className="muted">@ {candidate.odds_input}</span>
        </span>
      </div>
      <strong className="leg-odds">{money(candidate.stake)}</strong>
      {added !== null ? (
        <span className="muted">
          Added as bet #{added}. Run the optimizer again to include it.
        </span>
      ) : step === 'confirm' ? (
        <span className="confirm">
          <span className="muted">This only records the bet here. It doesn&apos;t place it with a bookmaker.</span>
          <button type="button" className="link" onClick={add}>
            Record it
          </button>
          <button type="button" className="link" onClick={() => setStep('idle')}>
            Cancel
          </button>
        </span>
      ) : (
        <button type="button" className="secondary" disabled={step === 'saving'} onClick={() => setStep('confirm')}>
          Add to Bet Slip
        </button>
      )}
      {error && <p className="error">{error}</p>}
    </li>
  )
}
