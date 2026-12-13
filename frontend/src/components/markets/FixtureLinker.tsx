import { useState } from 'react'
import { apiCall } from '../../api'
import type { FixtureList, Match } from '../../api'
import { shortDate } from './marketsText'

interface Props {
  match: Match
  configured: boolean
  onChanged: () => void // the match was linked or unlinked
}

/** Link one of your matches to an OddsPapi fixture (searched from the day before to the day after). */
export default function FixtureLinker({ match, configured, onChanged }: Props) {
  const [list, setList] = useState<FixtureList | null>(null)
  const [filter, setFilter] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function run(action: () => Promise<unknown>, after?: () => void) {
    setBusy(true)
    setError(null)
    try {
      await action()
      after?.()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  const search = () =>
    run(async () => setList(await apiCall<FixtureList>('GET', `/api/markets/fixtures?match_id=${match.id}`)))
  const link = (fixtureId: string) =>
    run(() => apiCall('PUT', `/api/matches/${match.id}/oddspapi-fixture`, { fixture_id: fixtureId }), onChanged)
  const unlink = () => run(() => apiCall('DELETE', `/api/matches/${match.id}/oddspapi-fixture`), onChanged)

  if (match.oddspapi_fixture_id) {
    return (
      <div className="form-actions">
        <span>
          Linked to OddsPapi fixture <code>{match.oddspapi_fixture_id}</code>
        </span>
        <span className="spacer" />
        <button type="button" className="link danger" onClick={unlink} disabled={busy}>
          Unlink
        </button>
        {error && <p className="error">{error}</p>}
      </div>
    )
  }

  const needle = filter.trim().toLowerCase()
  const shown = (list?.fixtures ?? []).filter((f) =>
    [f.home, f.away, f.tournament, f.category].some((t) => t?.toLowerCase().includes(needle)),
  )

  return (
    <div className="fixture-linker">
      <p className="hint">
        Link this match to OddsPapi&apos;s fixture first. The list covers the day before to the day after the match
        date, and is kept for 12 hours, so searching again is free.
      </p>
      {!list && (
        <button type="button" className="secondary" onClick={search} disabled={busy || !configured}>
          {busy ? 'Searching…' : 'Find the fixture (may use 1 request)'}
        </button>
      )}
      {list && (
        <>
          <div className="field narrow-inline">
            <label htmlFor="fixture-filter">
              Filter {list.fixtures.length} fixtures ({list.date_from} to {list.date_to}
              {list.from_cache ? ', from cache' : ''})
            </label>
            <input
              id="fixture-filter"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              placeholder={`e.g. ${match.home_team}`}
            />
          </div>
          <div className="table-scroll fixture-list">
            <table>
              <thead>
                <tr>
                  <th>Fixture</th>
                  <th>Competition</th>
                  <th>Kick-off</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {shown.slice(0, 50).map((f) => (
                  <tr key={f.fixture_id}>
                    <td>
                      {f.home} v {f.away}
                      {!f.has_pinnacle && <span className="cell-sub">No Pinnacle line, so no fair price</span>}
                    </td>
                    <td>
                      {f.tournament}
                      <span className="cell-sub">{f.category}</span>
                    </td>
                    <td>{f.start_time ? shortDate(f.start_time) : '—'}</td>
                    <td>
                      <button type="button" className="secondary" onClick={() => link(f.fixture_id)} disabled={busy}>
                        Link
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {shown.length > 50 && <p className="muted">Showing 50 of {shown.length}. Type to narrow it down.</p>}
            {shown.length === 0 && <p className="empty">No fixture matches “{filter}”.</p>}
          </div>
        </>
      )}
      {error && <p className="error">{error}</p>}
    </div>
  )
}
