import { useState } from 'react'
import type { CalibrationSeries } from '../../api'
import { percent } from '../../format'
import { FORECAST_NAMES, OUTCOME_NAMES } from './labText'

const WIDTH = 640
const HEIGHT = 420
const LEFT = 52
const RIGHT = 20
const TOP = 16
const BOTTOM = 46

/** Chance given (across) against how often it happened (up). On the line = exactly right. */
export default function CalibrationChart({ series }: { series: CalibrationSeries }) {
  const [active, setActive] = useState<number | null>(null)
  const { bins } = series

  // The same range on both axes, or the "exactly right" line wouldn't mean anything.
  const low = Math.max(0, Math.floor(Math.min(...bins.map((b) => Math.min(b.low, b.predicted))) * 10) / 10)
  const high = Math.min(1, Math.ceil(Math.max(...bins.map((b) => Math.max(b.high, b.predicted))) * 10) / 10)
  const x = (p: number) => LEFT + ((p - low) / (high - low)) * (WIDTH - LEFT - RIGHT)
  const y = (p: number) => TOP + (1 - (p - low) / (high - low)) * (HEIGHT - TOP - BOTTOM)
  const step = high - low > 0.6 ? 0.2 : high - low > 0.25 ? 0.1 : 0.05
  const ticks = Array.from({ length: Math.floor((high - low) / step + 1e-9) + 1 }, (_, i) => low + i * step)
  const shown = active === null ? null : bins[active]

  return (
    <figure className="distribution calibration">
      <div className="chart-scroll">
        <div className="chart-frame">
          <svg
            viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
            role="group"
            aria-label={`${FORECAST_NAMES[series.forecast]}, ${OUTCOME_NAMES[series.outcome]}: chance given against how often it happened`}
          >
            {ticks.map((p) => (
              <g key={p}>
                <line className="grid" x1={LEFT} x2={WIDTH - RIGHT} y1={y(p)} y2={y(p)} />
                <text x={LEFT - 8} y={y(p) + 4} textAnchor="end">
                  {percent(p, 0)}
                </text>
                <text x={x(p)} y={HEIGHT - BOTTOM + 18} textAnchor="middle">
                  {percent(p, 0)}
                </text>
              </g>
            ))}
            <text x={(LEFT + WIDTH - RIGHT) / 2} y={HEIGHT - 6} textAnchor="middle">
              Chance given
            </text>
            <text transform={`translate(13 ${(TOP + HEIGHT - BOTTOM) / 2}) rotate(-90)`} textAnchor="middle">
              How often it happened
            </text>
            <line className="average" x1={x(low)} y1={y(low)} x2={x(high)} y2={y(high)} />
            {bins.map((b, i) => (
              <g
                key={i}
                className={`calibration-point ${active === i ? 'active' : ''}`}
                tabIndex={0}
                role="img"
                aria-label={`${b.count} matches given ${percent(b.predicted, 1)} on average: it happened ${percent(b.observed, 1)} of the time`}
                onPointerEnter={() => setActive(i)}
                onPointerLeave={() => setActive(null)}
                onFocus={() => setActive(i)}
                onBlur={() => setActive(null)}
              >
                <rect className="hit" x={x(b.predicted) - 12} y={y(b.high) - 6} width={24} height={y(b.low) - y(b.high) + 12} />
                <line className="whisker" x1={x(b.predicted)} x2={x(b.predicted)} y1={y(b.low)} y2={y(b.high)} />
                <circle cx={x(b.predicted)} cy={y(b.observed)} r={5} />
              </g>
            ))}
          </svg>
          {shown && (
            <div
              className="chart-tooltip"
              style={{
                left: `${(x(shown.predicted) / WIDTH) * 100}%`,
                top: `max(112px, ${(y(shown.high) / HEIGHT) * 100}%)`,
                transform: `translate(-${(x(shown.predicted) / WIDTH) * 100}%, calc(-100% - 8px))`,
              }}
            >
              <strong>Happened {percent(shown.observed, 1)}</strong>
              <span>Given {percent(shown.predicted, 1)}</span>
              <span>
                95% interval {percent(shown.low, 1)} to {percent(shown.high, 1)}
              </span>
              <span>{shown.count.toLocaleString()} matches</span>
            </div>
          )}
        </div>
      </div>
      <details>
        <summary>Show as a table</summary>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Chance given</th>
                <th>Happened</th>
                <th>95% interval</th>
                <th>Matches</th>
              </tr>
            </thead>
            <tbody>
              {bins.map((b, i) => (
                <tr key={i}>
                  <td>{percent(b.predicted, 1)}</td>
                  <td>{percent(b.observed, 1)}</td>
                  <td>
                    {percent(b.low, 1)} to {percent(b.high, 1)}
                  </td>
                  <td>{b.count.toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  )
}
