import { useState } from 'react'
import { Link } from 'react-router'
import type { Exposure, ExposureProbability } from '../api'
import ScenarioTable from '../components/exposure/ScenarioTable'
import DistributionChart from '../components/probability/DistributionChart'
import LiveScores from '../components/probability/LiveScores'
import { stage } from '../components/probability/liveText'
import ProbabilityPanel from '../components/probability/ProbabilityPanel'
import { chance, money, signedMoney } from '../format'
import { useRefreshWhenDue } from '../useRefreshWhenDue'
import { useResource } from '../useResource'

/** e.g. plural(1, 'match', 'matches') -> "1 match", plural(2, ...) -> "2 matches" */
function plural(n: number, one: string, many: string): string {
  return `${n} ${n === 1 ? one : many}`
}

export default function ExposurePage() {
  // X in "chance of losing more than $X". null = the backend's default, half the open stake.
  const [lossOver, setLossOver] = useState<number | null>(null)
  const { data, error, reload } = useResource<Exposure>(
    lossOver === null ? '/api/exposure' : `/api/exposure?loss_over=${lossOver}`,
  )

  useRefreshWhenDue(data?.probability ?? null, reload)

  // Includes the "too many scenarios" message, which the backend sends as a 422.
  if (error) return <p className="error banner">{error}</p>
  if (!data) return <p className="muted">Loading…</p>

  if (data.open_bet_count === 0) {
    return (
      <p className="empty">
        No open bets, so nothing is at stake. Add bets on the <Link to="/bets">Bet Slip</Link>.
      </p>
    )
  }

  const worst = data.worst_case ?? 0
  const best = data.best_case ?? 0
  const dimensions = [
    data.matches.length > 0 && plural(data.matches.length, 'match', 'matches'),
    data.events.length > 0 && plural(data.events.length, 'custom event', 'custom events'),
  ].filter(Boolean)

  return (
    <>
      <dl className="tiles">
        <div className="tile">
          <dt>Open stake</dt>
          <dd>{money(data.open_stake)}</dd>
          <dd className="tile-sub">{plural(data.open_bet_count, 'open bet', 'open bets')}</dd>
        </div>
        <div className="tile">
          <dt>Worst case</dt>
          <dd className={worst < 0 ? 'negative' : worst > 0 ? 'positive' : ''}>{signedMoney(worst)}</dd>
        </div>
        <div className="tile">
          <dt>Best case</dt>
          <dd className={best < 0 ? 'negative' : best > 0 ? 'positive' : ''}>{signedMoney(best)}</dd>
        </div>
        <div className="tile">
          <dt>Scenarios</dt>
          <dd>{data.scenario_count.toLocaleString()}</dd>
          <dd className="tile-sub">{dimensions.join(' · ')}</dd>
        </div>
      </dl>

      {data.probability && <LiveScores block={data.probability} />}

      {data.probability && <ProbabilityTiles p={data.probability} onLossOver={setLossOver} />}

      {data.probability && data.probability.available && data.probability.expected !== null && (
        <section className="card wide exposure-card distribution-card">
          <h2>How likely is each result?</h2>
          <p className="hint">Total P/L of all your open bets, from {stage(data.probability.in_play)} probabilities.</p>
          <DistributionChart bars={data.probability.distribution} expected={data.probability.expected} />
        </section>
      )}

      {data.probability && <ProbabilityPanel block={data.probability} onChanged={reload} />}

      <section className="card wide exposure-card">
        <h2>Every way it can go</h2>
        <p className="hint">
          Each row is one outcome of the remaining matches and events, worst first. Scores that settle every bet
          the same way are grouped into one row; the small grey line under each match lists them. Click ▸ to see each
          bet&apos;s profit.
        </p>
        <ScenarioTable exposure={data} />
        <p className="footnote">
          Scores above {data.max_goals_per_team} goals per team are ignored{tailNote(data.probability)}.
        </p>
      </section>
    </>
  )
}

/** How much probability the ignored scores hold, at most, for any one match. */
function tailNote(p: ExposureProbability | null): string {
  if (!p?.available || p.matches.length === 0) return ''
  const most = Math.max(...p.matches.map((m) => m.tail_mass ?? 0))
  return ` (${chance(most)} of the ${stage(p.in_play)} probability at most, shared out over the other scores)`
}

function ProbabilityTiles({ p, onLossOver }: { p: ExposureProbability; onLossOver: (x: number) => void }) {
  if (p.expected === null || p.chance_up === null || p.chance_lose_more === null) return null
  return (
    <dl className="tiles three">
      <div className="tile">
        <dt>Expected P/L ({stage(p.in_play)})</dt>
        <dd className={p.expected < 0 ? 'negative' : p.expected > 0 ? 'positive' : ''}>{signedMoney(p.expected)}</dd>
        <dd className="tile-sub">the average over many tries, not a prediction</dd>
      </div>
      <div className="tile">
        <dt>Chance of finishing up ({stage(p.in_play)})</dt>
        <dd>{chance(p.chance_up)}</dd>
        <dd className="tile-sub">total P/L above $0</dd>
      </div>
      <div className="tile">
        <dt>
          {/* The key resets the box when the default changes, e.g. after a new bet. */}
          <LossInput key={p.loss_threshold} value={p.loss_threshold} onCommit={onLossOver} />
        </dt>
        <dd>{chance(p.chance_lose_more)}</dd>
        <dd className="tile-sub">{stage(p.in_play)}</dd>
      </div>
    </dl>
  )
}

function LossInput({ value, onCommit }: { value: number; onCommit: (x: number) => void }) {
  const [text, setText] = useState(String(value))
  function commit() {
    const n = Number(text)
    if (text.trim() === '' || !Number.isFinite(n) || n < 0) setText(String(value))
    else if (n !== value) onCommit(n)
  }
  return (
    <label className="loss-input">
      Chance of losing more than $
      <input
        inputMode="decimal"
        className="money-input"
        value={text}
        onChange={(e) => setText(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => e.key === 'Enter' && e.currentTarget.blur()}
      />
    </label>
  )
}
