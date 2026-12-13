import { useState } from 'react'
import { apiCall } from '../../api'
import type { BookmakerChoice } from '../../api'

interface Props {
  choice: BookmakerChoice
  onSaved: (choice: BookmakerChoice) => void
}

const PINNACLE = 'pinnacle'

/** "My bookmakers": best prices and edges only count books you can actually bet at. */
export default function BookmakerPicker({ choice, onSaved }: Props) {
  const [picked, setPicked] = useState<string[]>(choice.selected)
  const [filter, setFilter] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)

  const changed = [...picked].sort().join() !== [...choice.selected].sort().join()
  const toggle = (b: string) => setPicked((list) => (list.includes(b) ? list.filter((x) => x !== b) : [...list, b]))

  async function save() {
    setSaving(true)
    setError(null)
    try {
      onSaved(await apiCall<BookmakerChoice>('PUT', '/api/markets/bookmakers', { bookmakers: picked }))
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setSaving(false)
    }
  }

  const needle = filter.trim().toLowerCase()
  const shown = (choice.available ?? []).filter((b) => b.toLowerCase().includes(needle))

  return (
    <section className="card wide">
      <h2>My bookmakers</h2>
      <p className="hint">
        Pick the books you can bet at. Best prices and edges only come from these. Pinnacle is always fetched,
        because its prices give the fair price, but it only counts for best price if you pick it.
      </p>

      {choice.available === null ? (
        <>
          <p className="muted">
            Saved: {choice.selected.length > 0 ? choice.selected.join(', ') : 'none yet'}.
          </p>
          {choice.error && <p className="muted">{choice.error}</p>}
        </>
      ) : (
        <>
          <div className="row">
            <div className="field narrow-inline">
              <label htmlFor="book-filter">Filter ({choice.available.length} on your plan)</label>
              <input id="book-filter" value={filter} onChange={(e) => setFilter(e.target.value)} placeholder="e.g. bet365" />
            </div>
          </div>
          <div className="chip-list">
            {shown.map((b) => (
              <button
                key={b}
                type="button"
                className={`chip ${picked.includes(b) ? 'active' : ''}`}
                aria-pressed={picked.includes(b)}
                onClick={() => toggle(b)}
              >
                {b}
                {b === PINNACLE && ' (fair price)'}
              </button>
            ))}
            {shown.length === 0 && <span className="muted">No bookmaker matches “{filter}”.</span>}
          </div>
          <div className="form-actions">
            <span className="muted">
              {picked.length === 0 ? 'None picked yet.' : `Picked: ${[...picked].sort().join(', ')}`}
            </span>
            <span className="spacer" />
            <button type="button" className="primary" onClick={save} disabled={!changed || saving}>
              {saving ? 'Saving…' : 'Save my bookmakers'}
            </button>
          </div>
          {error && <p className="error">{error}</p>}
        </>
      )}
    </section>
  )
}
