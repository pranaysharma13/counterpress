import type { GridCell, ModelSettings, TuningResults } from '../../api'
import { intervalText, sameSettings } from './labText'

const same = (a: { xi: number; prior_sd: number }, b: { xi: number; prior_sd: number }) =>
  a.xi === b.xi && a.prior_sd === b.prior_sd

/** Log loss for every pair of settings. The tint only repeats what the numbers say. */
export default function SettingsGrid({ tuning, app }: { tuning: TuningResults; app: ModelSettings }) {
  const { grid } = tuning
  const halfLives = [...new Set(grid.map((c) => c.half_life_days))].sort((a, b) => a - b)
  const priors = [...new Set(grid.map((c) => c.prior_sd))].sort((a, b) => a - b)
  const losses = grid.map((c) => c.log_loss)
  const best = Math.min(...losses)
  const spread = Math.max(...losses) - best || 1

  const cell = (halfLife: number, prior: number): GridCell | undefined =>
    grid.find((c) => c.half_life_days === halfLife && c.prior_sd === prior)

  return (
    <div className="table-scroll">
      <table className="settings-grid">
        <thead>
          <tr>
            <th scope="col">Half-life ↓ / prior SD →</th>
            {priors.map((p) => (
              <th key={p} scope="col">
                {p}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {halfLives.map((h) => (
            <tr key={h}>
              <th scope="row">{Math.round(h)} days</th>
              {priors.map((p) => {
                const c = cell(h, p)
                if (!c) return <td key={p}>–</td>
                const strength = 1 - (c.log_loss - best) / spread
                const tags = [same(c, tuning.best) && 'best', same(c, tuning.today) && 'original', sameSettings(c, app) && 'app'].filter(
                  Boolean,
                )
                return (
                  <td
                    key={p}
                    className={tags.length ? 'marked' : ''}
                    style={{ background: `color-mix(in srgb, var(--chart-gain) ${Math.round(strength * 35)}%, transparent)` }}
                    title={`Compared with the original settings: ${intervalText(c.versus_today)}`}
                  >
                    {c.log_loss.toFixed(4)}
                    <span className="cell-sub">{tags.join(' · ') || '\u00a0'}</span>
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
