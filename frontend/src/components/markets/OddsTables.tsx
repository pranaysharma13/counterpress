import type { MarketKind, MarketOdds, MarketOutcome, Match, PriceQuote } from '../../api'
import { describeLeg } from '../../legs'
import type { HedgePrefill } from '../../legs'
import { edgeClass, edgeText, hoursAgo, KIND_TITLES } from './marketsText'

interface Props {
  odds: MarketOdds
  match: Match
  onHedge: ((prefill: HedgePrefill) => void) | null // null once the match has kicked off: these are pre-match prices
}

const KINDS: MarketKind[] = ['match_result', 'over_under', 'handicap', 'btts']

/** A price with its bookmaker, when it last moved, and a flag if it hasn't moved in over 24 h. */
function Quote({ q, showBook = true }: { q: PriceQuote | null; showBook?: boolean }) {
  if (!q) return <span className="muted">—</span>
  return (
    <>
      {q.price.toFixed(2)}
      {showBook && <span className="cell-sub">{q.bookmaker}</span>}
      <span className="cell-sub">
        moved {hoursAgo(q.hours_since_change)}
        {q.stale && (
          <span className="badge small stale" title="This price hasn't changed in over 24 hours. It may be out of date.">
            stale?
          </span>
        )}
      </span>
    </>
  )
}

function Edge({ edge }: { edge: number | null }) {
  return edge === null ? <span className="muted">—</span> : <span className={edgeClass(edge)}>{edgeText(edge)}</span>
}

export default function OddsTables({ odds, match, onHedge }: Props) {
  const teams = { home_team: match.home_team, away_team: match.away_team }
  const describe = (kind: MarketKind, o: Pick<MarketOutcome, 'selection' | 'line'>) =>
    describeLeg({ ...teams, market: kind, selection: o.selection, line: o.line, description: null })

  const hedge = (kind: MarketKind, o: MarketOutcome) =>
    o.best &&
    onHedge?.({
      matchId: match.id,
      market: kind,
      selection: o.selection,
      line: o.line,
      decimalOdds: o.best.price,
      bookmaker: o.best.bookmaker,
    })

  return (
    <>
      {odds.your_legs.length > 0 && (
        <section className="market-section">
          <h3>Your open legs on this match</h3>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Leg</th>
                  <th>Your odds</th>
                  <th>Fair price</th>
                  <th>
                    Edge<span className="th-sub">your odds vs fair</span>
                  </th>
                  <th>
                    {onHedge ? 'Best now' : 'Best pre-match'}<span className="th-sub">your books</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {odds.your_legs.map((l) => (
                  <tr key={l.leg_id}>
                    <td>
                      {describeLeg({ ...teams, market: l.market, selection: l.selection, line: l.line, description: null })}
                      <span className="cell-sub">
                        Bet #{l.bet_id}
                        {l.in_parlay ? ' (parlay leg)' : ''}
                        {!l.found && ' · this line isn’t in the fetched prices'}
                      </span>
                    </td>
                    <td>{l.odds_decimal.toFixed(2)}</td>
                    <td>{l.fair_price === null ? <span className="muted">—</span> : l.fair_price.toFixed(2)}</td>
                    <td>
                      <Edge edge={l.edge} />
                    </td>
                    <td>
                      <Quote q={l.best} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {odds.markets.length === 0 && (
        <p className="empty">None of your bookmakers or Pinnacle had prices in these markets for this fixture.</p>
      )}

      {KINDS.map((kind) => {
        const rows = odds.markets
          .filter((m) => m.kind === kind)
          .flatMap((m) => m.outcomes.map((o) => ({ marketId: m.market_id, o })))
        if (rows.length === 0) return null
        return (
          <details key={kind} className="market-section" open={rows.length <= 12}>
            <summary>
              <h3>{KIND_TITLES[kind]}</h3>
              <span className="muted">{rows.length} prices</span>
            </summary>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Selection</th>
                    <th>
                      Best price<span className="th-sub">your books</span>
                    </th>
                    <th>Pinnacle</th>
                    <th>
                      Fair price<span className="th-sub">Pinnacle, margin removed</span>
                    </th>
                    <th>
                      Edge<span className="th-sub">best vs fair</span>
                    </th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {rows.map(({ marketId, o }) => (
                    <tr key={`${marketId}-${o.selection}`}>
                      <td>{describe(kind, o)}</td>
                      <td>
                        <Quote q={o.best} />
                      </td>
                      <td>
                        <Quote q={o.pinnacle} showBook={false} />
                      </td>
                      <td>{o.fair_price === null ? <span className="muted">—</span> : o.fair_price.toFixed(2)}</td>
                      <td>
                        <Edge edge={o.edge} />
                      </td>
                      <td>
                        {o.best && onHedge && (
                          <button type="button" className="link" onClick={() => hedge(kind, o)}>
                            Use as hedge candidate
                          </button>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        )
      })}
    </>
  )
}
