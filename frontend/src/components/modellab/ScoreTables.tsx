import type { Scoreboard } from '../../api'
import { percent } from '../../format'
import { droppedText, FORECAST_NAMES, intervalText } from './labText'

/** Every forecast on the same matches, then how far each model is from the others. */
export function ScoreTable({ board }: { board: Scoreboard }) {
  if (board.count === 0) return <p className="muted">{droppedText(board.dropped)}</p>
  return (
    <>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Forecast</th>
              <th>Log loss</th>
              <th>Brier</th>
              <th>Share of the gap closed</th>
            </tr>
          </thead>
          <tbody>
            {board.rows.map((r) => (
              <tr key={r.forecast}>
                <td>{FORECAST_NAMES[r.forecast]}</td>
                <td>{r.log_loss.toFixed(4)}</td>
                <td>{r.brier.toFixed(4)}</td>
                <td>{r.gap_closed ? intervalText(r.gap_closed, (n) => percent(n, 0)) : '–'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="footnote">
        {board.count.toLocaleString()} matches, the same for every row. {droppedText(board.dropped)}
      </p>
      <details className="lab-details">
        <summary>Differences, with 95% intervals</summary>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Below 0 = the model is better</th>
                <th>Log loss</th>
                <th>Brier</th>
              </tr>
            </thead>
            <tbody>
              {board.differences.map((d) => (
                <tr key={`${d.forecast}-${d.versus}`}>
                  <td>
                    {FORECAST_NAMES[d.forecast]} − {FORECAST_NAMES[d.versus].toLowerCase()}
                  </td>
                  <td>{intervalText(d.log_loss)}</td>
                  <td>{intervalText(d.brier)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </>
  )
}
