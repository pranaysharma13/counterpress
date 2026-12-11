import { Link } from 'react-router'
import type { Exposure } from '../api'
import ScenarioTable from '../components/exposure/ScenarioTable'
import { money, signedMoney } from '../format'
import { useResource } from '../useResource'

function plural(n: number, word: string): string {
  return `${n} ${word}${n === 1 ? '' : 's'}`
}

export default function ExposurePage() {
  const { data, error } = useResource<Exposure>('/api/exposure')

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
    data.matches.length > 0 && plural(data.matches.length, 'match'),
    data.events.length > 0 && plural(data.events.length, 'custom event'),
  ].filter(Boolean)

  return (
    <>
      <dl className="tiles">
        <div className="tile">
          <dt>Open stake</dt>
          <dd>{money(data.open_stake)}</dd>
          <dd className="tile-sub">{plural(data.open_bet_count, 'open bet')}</dd>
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

      <section className="card wide exposure-card">
        <h2>Every way it can go</h2>
        <p className="hint">
          Each row is one outcome of the remaining matches and events, worst first. Scores that settle every bet
          the same way are grouped into one row; hover a match cell to see which scores. Click ▸ to see each
          bet&apos;s profit.
        </p>
        <ScenarioTable exposure={data} />
        <p className="footnote">
          Scores above {data.max_goals_per_team} goals per team are ignored. No probabilities yet: this shows what
          can happen, not how likely it is.
        </p>
      </section>
    </>
  )
}
