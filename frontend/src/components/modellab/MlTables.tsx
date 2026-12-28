import type { MlComparison, MlForecast, MlTestPart } from '../../api'
import { intervalText, VERDICTS } from './labText'
import { findDifference, inSentence, leftOutText, MARKET_NAMES, MARKETS, ML_NAMES } from './mlText'

/** Log loss per forecast. Within a column, every forecast is scored on the same matches. */
export function LossTable({ comparison, names }: { comparison: MlComparison; names: MlForecast[] }) {
  return (
    <div className="table-scroll ml-table">
      <table>
        <thead>
          <tr>
            <th>Log loss, lower is better</th>
            {MARKETS.map((m) => (
              <th key={m}>{MARKET_NAMES[m]}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {names.map((name) => (
            <tr key={name}>
              <td>{ML_NAMES[name]}</td>
              {MARKETS.map((m) => (
                <td key={m}>{comparison[m].log_loss[name]?.toFixed(4) ?? '–'}</td>
              ))}
            </tr>
          ))}
          <tr>
            <td>Matches</td>
            {MARKETS.map((m) => (
              <td key={m}>{comparison[m].count.toLocaleString()}</td>
            ))}
          </tr>
        </tbody>
      </table>
    </div>
  )
}

export interface DifferenceRow {
  comparison: MlComparison
  forecast: MlForecast
  versus: MlForecast
  note?: string
}

export function DifferenceTable({ rows }: { rows: DifferenceRow[] }) {
  return (
    <div className="table-scroll ml-table">
      <table>
        <thead>
          <tr>
            <th>Difference, below 0 favours the first</th>
            {MARKETS.map((m) => (
              <th key={m}>{MARKET_NAMES[m]}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map(({ comparison, forecast, versus, note }) => (
            <tr key={`${forecast}-${versus}`}>
              <td>
                {ML_NAMES[forecast]} − {inSentence(versus)}
                {note && <span className="cell-sub">{note}</span>}
              </td>
              {MARKETS.map((m) => {
                const d = findDifference(comparison, m, forecast, versus)
                return (
                  <td key={m}>
                    {d ? intervalText(d.log_loss) : '–'}
                    {d && <span className="cell-sub">{VERDICTS[d.verdict]}</span>}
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

/** One group of test matches: all of them, or one season. */
export function TestTables({ part, chosen, decides }: { part: MlTestPart; chosen: MlForecast; decides: boolean }) {
  // One table for all four, so on the matches with odds. A market without any falls back to every match.
  const shown = Object.fromEntries(
    MARKETS.map((m) => [m, part.with_odds[m].count > 0 ? part.with_odds[m] : part.every_match[m]]),
  ) as MlComparison
  return (
    <>
      <LossTable comparison={shown} names={['goals_model', 'no_shots', chosen, 'average']} />
      <DifferenceTable
        rows={[
          { comparison: part.every_match, forecast: chosen, versus: 'goals_model', note: decides ? 'this one decides' : undefined },
          { comparison: part.every_match, forecast: chosen, versus: 'no_shots' },
          { comparison: part.every_match, forecast: 'no_shots', versus: 'goals_model' },
          { comparison: part.with_odds, forecast: chosen, versus: 'average' },
          { comparison: part.with_odds, forecast: 'goals_model', versus: 'average' },
        ]}
      />
      <p className="footnote">
        Differences between models use all {part.every_match.result.count.toLocaleString()} matches. The log losses, and the
        differences from the market, need complete market-average odds. {leftOutText(part.with_odds)} Brackets are 95% intervals.
      </p>
    </>
  )
}
