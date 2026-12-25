import { useEffect, useState } from 'react'
import { Link, useNavigate } from 'react-router'
import { apiCall } from '../api'
import type { BookmakerChoice, MarketOdds, MarketsStatus, Match } from '../api'
import BookmakerPicker from '../components/markets/BookmakerPicker'
import FixtureLinker from '../components/markets/FixtureLinker'
import { fetchedAgo } from '../components/markets/marketsText'
import OddsTables from '../components/markets/OddsTables'
import QuotaBar from '../components/markets/QuotaBar'
import type { HedgePrefill } from '../legs'
import { useNow } from '../useNow'
import { useResource } from '../useResource'

/** The odds shown, tagged with the match they belong to (so switching matches never shows stale ones). */
interface Shown {
  matchId: number
  odds: MarketOdds | null
  reused: boolean // "Fetch odds" returned a snapshot under 5 minutes old, so no request was spent
}

export default function MarketsPage() {
  const status = useResource<MarketsStatus>('/api/markets/status')
  const books = useResource<BookmakerChoice>('/api/markets/bookmakers')
  const matches = useResource<Match[]>('/api/matches')
  const navigate = useNavigate()
  const now = useNow()

  const [pickedId, setPickedId] = useState<number | null>(null)
  const [shown, setShown] = useState<Shown | null>(null)
  const [fetchError, setFetchError] = useState<string | null>(null)
  const [fetching, setFetching] = useState(false)

  // Market Check is pre-match only, so offer matches that haven't finished.
  const upcoming = (matches.data ?? []).filter((m) => m.home_goals === null)
  const match = upcoming.find((m) => m.id === pickedId) ?? upcoming[0] ?? null
  const matchId = match?.id ?? null
  const linkedFixture = match?.oddspapi_fixture_id ?? null
  // A known kick-off decides. Without one, entering a live score means the match has started.
  const kickedOff = match !== null && (match.kickoff ? now >= Date.parse(match.kickoff) : match.has_live_score)

  // Show the last fetched odds for the linked match, if any (free: read from our database).
  useEffect(() => {
    if (matchId === null || !linkedFixture) return
    const controller = new AbortController()
    apiCall<MarketOdds>('GET', `/api/markets/matches/${matchId}/odds`, undefined, controller.signal)
      .then((odds) => setShown({ matchId, odds, reused: false }))
      .catch(() => {
        if (!controller.signal.aborted) setShown({ matchId, odds: null, reused: false }) // nothing fetched yet
      })
    return () => controller.abort()
  }, [matchId, linkedFixture])

  async function fetchOdds() {
    if (!match) return
    setFetching(true)
    setFetchError(null)
    try {
      const odds = await apiCall<MarketOdds>('POST', `/api/markets/matches/${match.id}/odds`)
      setShown({ matchId: match.id, odds, reused: odds.from_cache })
      matches.reload() // the response can bring a new kick-off time
    } catch (err) {
      setFetchError(err instanceof Error ? err.message : String(err))
    } finally {
      setFetching(false)
      status.reload() // the quota changed (or the error might be about it)
    }
  }

  const sendToHedge = (hedgePrefill: HedgePrefill) => navigate('/hedge', { state: { hedgePrefill } })

  const configured = status.data?.configured ?? false
  const remaining = status.data?.quota?.remaining
  const mine = books.data?.selected ?? []
  const odds = shown && match && shown.matchId === match.id && linkedFixture ? shown.odds : null
  const booksChanged = odds !== null && mine.some((b) => !odds.requested_bookmakers.includes(b))

  return (
    <>
      <QuotaBar status={status.data} error={status.error} />

      {books.error && <p className="error banner">{books.error}</p>}
      {books.data && <BookmakerPicker key={books.data.selected.join()} choice={books.data} onSaved={books.reload} />}

      <section className="card wide markets-card">
        <h2>Market check</h2>
        <p className="hint">
          Compare your bets with today&apos;s prices. Fair price is Pinnacle&apos;s price with its margin removed; edge is
          price × fair probability − 1. A market with no complete Pinnacle line has no fair price.
        </p>

        {matches.error && <p className="error banner">{matches.error}</p>}
        {matches.data && upcoming.length === 0 && (
          <p className="empty">
            No upcoming matches. Add one on the <Link to="/bets">Bet Slip</Link>.
          </p>
        )}

        {match && (
          <>
            <div className="field narrow-inline">
              <label htmlFor="markets-match">Match</label>
              <select id="markets-match" value={match.id} onChange={(e) => setPickedId(Number(e.target.value))}>
                {upcoming.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label} ({m.match_date}){m.oddspapi_fixture_id ? ' · linked' : ''}
                  </option>
                ))}
              </select>
            </div>

            <FixtureLinker key={match.id} match={match} configured={configured} onChanged={matches.reload} />

            {linkedFixture && (
              <div className="form-actions">
                {mine.length === 0 ? (
                  <span className="note">Pick your bookmakers above first. Best prices only come from those.</span>
                ) : (
                  <span className="muted">Pinnacle + {mine.join(', ')}</span>
                )}
                <span className="spacer" />
                {odds && (
                  <span className="muted">
                    {fetchedAgo(odds.fetched_at, now)}
                    {shown?.reused && ' (reused, no request spent)'}
                  </span>
                )}
                <button
                  type="button"
                  className="primary"
                  onClick={fetchOdds}
                  disabled={!configured || mine.length === 0 || fetching || kickedOff}
                >
                  {fetching
                    ? 'Fetching…'
                    : remaining === undefined
                      ? 'Fetch odds'
                      : `Fetch odds (uses 1 of ${remaining} remaining)`}
                </button>
              </div>
            )}
            {linkedFixture && kickedOff && (
              <p className="note">
                This match has kicked off, so no more odds are fetched: they would replace the last pre-match ones.
                {odds && ' The prices below are pre-match and no longer on offer, so they can’t be sent to the Hedge tab.'}
              </p>
            )}
            {fetchError && <p className="error">{fetchError}</p>}
            {booksChanged && (
              <p className="note">
                Your bookmakers changed since this fetch, so some of them have no prices here. Fetch again to include
                them.
              </p>
            )}

            {odds && <OddsTables odds={odds} match={match} onHedge={kickedOff ? null : sendToHedge} />}
          </>
        )}
      </section>

      <p className="footnote">
        Prices from OddsPapi, for your own analysis only. They aren&apos;t redistributed. They move constantly, so always
        check the bookmaker before you bet.
      </p>
    </>
  )
}
