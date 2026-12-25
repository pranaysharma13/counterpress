import { useState } from 'react'
import type { DistributionBar } from '../../api'
import { chance, signedMoney } from '../../format'

interface Props {
  bars: DistributionBar[]
  expected: number
}

// About the card's real width, so the text keeps its size.
const WIDTH = 1000
const HEIGHT = 260
const LEFT = 44
const RIGHT = 32
const TOP = 26
const BOTTOM = 30
const MAX_BAR = 24

/** Round gridline steps for the chance axis: at most 4 lines above 0. */
function chanceStep(top: number): number {
  return [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.25].find((s) => top / s <= 4) ?? 0.25
}

/** A column with rounded top corners and a square base. */
function column(x: number, y: number, width: number, height: number): string {
  const r = Math.min(4, width / 2, height)
  return `M${x},${y + height}V${y + r}Q${x},${y} ${x + r},${y}H${x + width - r}Q${x + width},${y} ${x + width},${y + r}V${y + height}Z`
}

/** What the bar holds, e.g. "−$10.00" or "+$5.00 to +$9.50". */
function range(b: DistributionBar): string {
  if (b.min_total === null || b.max_total === null) return `${signedMoney(b.low)} to ${signedMoney(b.high)}`
  return b.min_total === b.max_total
    ? signedMoney(b.min_total)
    : `${signedMoney(b.min_total)} to ${signedMoney(b.max_total)}`
}

/** How likely each total P/L is. Plain SVG: the backend has already grouped it into bars. */
export default function DistributionChart({ bars, expected }: Props) {
  const [active, setActive] = useState<number | null>(null)
  if (bars.length === 0) return null

  // Always include $0, so the split between losing and winning is visible.
  const low = Math.min(0, bars[0].low)
  const high = Math.max(0, bars[bars.length - 1].high)
  const span = high - low || 1
  const x = (v: number) => LEFT + ((v - low) / span) * (WIDTH - LEFT - RIGHT)
  const step = chanceStep(Math.max(...bars.map((b) => b.probability)))
  const top = Math.ceil(Math.max(...bars.map((b) => b.probability)) / step - 1e-9) * step
  const y = (p: number) => TOP + (1 - p / top) * (HEIGHT - TOP - BOTTOM)
  const gridlines = Array.from({ length: Math.round(top / step) + 1 }, (_, i) => i * step)

  // Label $0 and a few round slice edges on each side of it.
  const edges = [...new Set(bars.flatMap((b) => [b.low, b.high]))].sort((a, b) => a - b)
  const slice = bars.find((b) => b.high > b.low)
  const every = slice ? (slice.high - slice.low) * Math.max(1, Math.ceil(edges.length / 7)) : 1
  const ticks = [...new Set([0, ...edges.filter((e) => Math.abs(e / every - Math.round(e / every)) < 1e-6)])]

  const shown = active === null ? null : bars[active]
  const averageX = x(Math.min(high, Math.max(low, expected)))
  const labelLeft = averageX > WIDTH * 0.7
  const tooltipX = shown === null ? 0 : (x((shown.low + shown.high) / 2) / WIDTH) * 100

  return (
    <figure className="distribution">
      <figcaption className="chart-legend">
        <span>
          <i className="swatch loss" /> Losing overall
        </span>
        <span>
          <i className="swatch gain" /> Winning overall
        </span>
        {bars.some((b) => b.low === b.high && b.probability > 0) && (
          <span>
            <i className="swatch even" /> Breaking even
          </span>
        )}
      </figcaption>
      <div className="chart-scroll">
        <div className="chart-frame">
          <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} role="group" aria-label="Chance of each total profit or loss">
            {gridlines.map((p) => (
              <g key={p}>
                <line className="grid" x1={LEFT} x2={WIDTH - RIGHT} y1={y(p)} y2={y(p)} />
                <text className="axis" x={LEFT - 6} y={y(p) + 4} textAnchor="end">
                  {`${Math.round(p * 1000) / 10}%`}
                </text>
              </g>
            ))}
            {bars.map((b, i) => {
              const even = b.low === b.high
              const slot = even ? 14 : x(b.high) - x(b.low)
              const centre = even ? x(b.low) : (x(b.low) + x(b.high)) / 2
              const width = even ? 6 : Math.min(MAX_BAR, Math.max(2, slot - 2))
              const height = y(0) - y(b.probability)
              const kind = even ? 'even' : b.high <= 0 ? 'loss' : 'gain'
              if (b.probability === 0) return null
              return (
                <g
                  key={i}
                  className={`bar ${kind} ${active === i ? 'active' : ''}`}
                  tabIndex={0}
                  role="img"
                  aria-label={`${range(b)}: ${chance(b.probability)}`}
                  onPointerEnter={() => setActive(i)}
                  onPointerLeave={() => setActive(null)}
                  onFocus={() => setActive(i)}
                  onBlur={() => setActive(null)}
                >
                  {/* The whole slot reacts, not just the painted bar. */}
                  <rect className="hit" x={centre - slot / 2} y={TOP} width={slot} height={y(0) - TOP} />
                  <path d={column(centre - width / 2, y(b.probability), width, Math.max(height, 1))} />
                </g>
              )
            })}
            <line className="zero" x1={x(0)} x2={x(0)} y1={TOP} y2={y(0)} />
            <line className="average" x1={averageX} x2={averageX} y1={TOP - 6} y2={y(0)} />
            <text className="average-label" x={averageX + (labelLeft ? -6 : 6)} y={TOP - 10} textAnchor={labelLeft ? 'end' : 'start'}>
              Average {signedMoney(expected)}
            </text>
            {ticks.map((t) => (
              <text key={t} className="axis" x={x(t)} y={HEIGHT - 10} textAnchor="middle">
                {t === 0 ? '$0' : `${t < 0 ? '−' : '+'}$${Math.abs(t).toLocaleString()}`}
              </text>
            ))}
          </svg>
          {shown && (
            <div
              className="chart-tooltip"
              style={{
                left: `${tooltipX}%`,
                // Never above the chart's top edge, where it would be cut off.
                top: `max(62px, ${(y(shown.probability) / HEIGHT) * 100}%)`,
                // Slides from left-aligned to right-aligned, so it stays inside the chart.
                transform: `translate(-${tooltipX}%, calc(-100% - 8px))`,
              }}
            >
              <strong>{chance(shown.probability)}</strong>
              <span>{range(shown)}</span>
            </div>
          )}
        </div>
      </div>
      <details>
        <summary>Show as a table</summary>
        <table>
          <thead>
            <tr>
              <th>Total P/L</th>
              <th>Chance</th>
            </tr>
          </thead>
          <tbody>
            {bars
              .filter((b) => b.probability > 0)
              .map((b) => (
                <tr key={`${b.low}-${b.high}`}>
                  <td>{range(b)}</td>
                  <td>{chance(b.probability)}</td>
                </tr>
              ))}
          </tbody>
        </table>
      </details>
    </figure>
  )
}
