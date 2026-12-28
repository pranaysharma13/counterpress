import { useState } from 'react'
import type {
  BacktestReport,
  CalibrationOutcome,
  ExamPart,
  ExamResults,
  ExamRun,
  Forecast,
  InPlayComparison,
  InPlayDecision,
  ModelLab,
  ModelSettings,
  TuningResults,
} from '../api'
import CalibrationChart from '../components/modellab/CalibrationChart'
import {
  calibrationSentence,
  codeMayHaveChanged,
  confidenceSentence,
  decisionSentence,
  droppedText,
  edgeWarning,
  FORECAST_NAMES,
  inPlaySentence,
  intervalText,
  leadersSentence,
  OUTCOME_NAMES,
  scoreboardSentence,
  seasonRange,
  settingsText,
  signed,
  tuningSentence,
  VERDICTS,
} from '../components/modellab/labText'
import MachineLearning from '../components/modellab/MachineLearning'
import { ScoreTable } from '../components/modellab/ScoreTables'
import SectionBoundary from '../components/modellab/SectionBoundary'
import SettingsGrid from '../components/modellab/SettingsGrid'
import { percent } from '../format'
import { useResource } from '../useResource'

type View = 'exam' | 'extra' | 'tuning'

/** Two parts with a results file each, so a problem with one file never hides the other's results. */
export default function ModelLabPage() {
  return (
    <div className="lab">
      <nav className="lab-jump" aria-label="On this page">
        <a href="#backtest">Goals model backtest</a>
        <a href="#machine-learning">Machine learning</a>
      </nav>
      <SectionBoundary name="the backtest">
        <Backtest />
      </SectionBoundary>
      <SectionBoundary name="the machine-learning model">
        <MachineLearning />
      </SectionBoundary>
    </div>
  )
}

function Backtest() {
  const { data, error } = useResource<ModelLab>('/api/model-lab')
  const [picked, setPicked] = useState<View | null>(null)

  if (error) return <p className="error banner">{error}</p>
  if (!data) return <p className="muted">Loading…</p>

  const { tuning, exam } = data
  const views: { view: View; name: string; part: ExamPart | null; report: BacktestReport }[] = []
  if (exam) views.push({ view: 'exam', name: 'Exam', part: exam, report: exam.report })
  if (exam?.extra) views.push({ view: 'extra', name: 'Newer seasons', part: exam.extra, report: exam.extra.report })
  if (tuning) views.push({ view: 'tuning', name: 'Tuning', part: null, report: tuning.report })
  const current = views.find((v) => v.view === picked) ?? views[0]

  return (
    <>
      <section className="card" id="backtest">
        <h2>How good is the goals model?</h2>
        <p className="hint">
          A backtest: for every past match, the model is fitted only on matches before that day, then its prediction is
          scored against what happened. Lower scores are better.
        </p>
        {!tuning && !exam && (
          <div className="note">
            <strong>The backtest hasn’t been run yet.</strong> From the <code>backend/</code> folder, with the match data
            imported:
            <pre>
              python -m scripts.backtest check{'\n'}python -m scripts.backtest tune{'\n'}python -m scripts.backtest exam
            </pre>
          </div>
        )}
        {tuning && !exam && (
          <p className="note">
            Only the tuning has been run. Those seasons were used to choose the settings, so the honest test is still to
            come: <code>python -m scripts.backtest exam</code>
          </p>
        )}
        <ExamWarnings lab={data} />
        <Limits />
      </section>

      {current && (
        <>
          <div className="lab-views" role="group" aria-label="Seasons">
            {views.map((v) => (
              <button
                key={v.view}
                className={`chip ${v.view === current.view ? 'active' : ''}`}
                aria-pressed={v.view === current.view}
                onClick={() => setPicked(v.view)}
              >
                {v.name} · {seasonRange(v.report.seasons)}
              </button>
            ))}
          </div>
          {current.view === 'tuning' && (
            <p className="note">
              These seasons chose the tuned settings, so the tuned model’s scores here are flattering. They also include
              many matches played in empty stadiums (2020 and 2021), when home advantage was smaller than usual.
            </p>
          )}
          {current.view === 'extra' && (
            <p className="note">
              Compared with market-average odds only: Football-Data.co.uk reports that Pinnacle’s odds in their files have
              been out of date since July 2025. Results up to {current.report.last_match}.
            </p>
          )}
          <Report report={current.report} />
          {current.part && <TunedCard part={current.part} decision={current.view === 'exam' && exam ? exam.decision : null} />}
          {current.part?.in_play && (
            <InPlayCard
              comparison={current.part.in_play}
              decided={(current.view === 'exam' && exam?.in_play_decision) || null}
              settings={exam?.decision ?? null}
            />
          )}
        </>
      )}

      {tuning && <TuningCard tuning={tuning} app={data.app_settings} />}
      {data.exam_runs.length > 0 && <RunsCard runs={data.exam_runs} />}
    </>
  )
}

function ExamWarnings({ lab }: { lab: ModelLab }) {
  const runs = lab.exam_runs
  const tunedAgain =
    lab.exam && lab.tuning && (lab.exam.tuned.xi !== lab.tuning.best.xi || lab.exam.tuned.prior_sd !== lab.tuning.best.prior_sd)
  return (
    <>
      {runs.some((r) => r.different_settings) && (
        <p className="note bad">
          <strong>The exam was run again with different settings.</strong> That makes it a weaker test: settings can end up
          chosen because they did well on it.
        </p>
      )}
      {codeMayHaveChanged(runs) && (
        <p className="note bad">
          The code changed, or may have changed, between exam runs. If the change touched the model, the later run was a
          second look at the exam.
        </p>
      )}
      {tunedAgain && (
        <p className="note">The tuning has changed since the exam was run, so the exam below used other tuned settings.</p>
      )}
      {runs.length > 0 && runs[runs.length - 1].finished_at === null && (
        <p className="note">The last exam run stopped before the end, so it saved no results.</p>
      )}
    </>
  )
}

function Limits() {
  return (
    <details className="lab-details" open>
      <summary>What to keep in mind</summary>
      <ul>
        <li>
          Closing odds know the line-ups and late news. The model only sees past scores, so losing to the market is
          expected.
        </li>
        <li>
          The backtest refits the model before every match date. The app is only as current as your last import and refit,
          so real use will be a little worse.
        </li>
        <li>
          The original prior SD and the 20-match limit were informed by a trial fit on all the files, including the exam seasons.
          No predictions were scored then, but the exam isn’t perfectly untouched.
        </li>
        <li>The tuning seasons include matches played in empty stadiums.</li>
      </ul>
    </details>
  )
}

function Report({ report }: { report: BacktestReport }) {
  return (
    <>
      <section className="card">
        <h2>Scoreboard: match result</h2>
        <p className="lab-sentence">{scoreboardSentence(report.result, 'match results')}</p>
        <ScoreTable board={report.result} />
        <p className="footnote">
          The naive guess is how often home wins, draws and away wins happened in earlier matches of the league.
          Share of the gap closed: 0% is no better than the naive guess, 100% is as good as{' '}
          {report.result.gap_reference === 'average' ? 'the market average' : 'Pinnacle'}.
        </p>
      </section>
      <section className="card">
        <h2>Scoreboard: over/under 2.5 goals</h2>
        <p className="lab-sentence">{scoreboardSentence(report.over_under, 'over/under 2.5')}</p>
        <ScoreTable board={report.over_under} />
      </section>
      <CalibrationCard report={report} />
      <HalfTimeCard report={report} />
      <ConfidenceCard report={report} />
    </>
  )
}

function CalibrationCard({ report }: { report: BacktestReport }) {
  const [outcome, setOutcome] = useState<CalibrationOutcome>('home')
  const [forecast, setForecast] = useState<Forecast>('model_today')
  const forOutcome = report.calibration.filter((c) => c.outcome === outcome)
  // The forecast picked for one group of seasons may not exist in another (no Pinnacle in the newest).
  const series = forOutcome.find((c) => c.forecast === forecast) ?? forOutcome[0]
  const outcomes = [...new Set(report.calibration.map((c) => c.outcome))]

  return (
    <section className="card">
      <h2>Calibration: do the chances mean what they say?</h2>
      <p className="lab-sentence">
        {series ? calibrationSentence(series) : 'No match had complete closing odds, so there is nothing to show.'}
      </p>
      <p className="hint">
        Matches are sorted by the chance they were given and cut into 10 equal groups. On the dashed line, something given
        30% happened 30% of the time. The vertical lines are 95% intervals.
      </p>
      <div className="lab-filters">
        <div className="lab-views" role="group" aria-label="Outcome">
          {outcomes.map((o) => (
            <button key={o} className={`chip ${o === outcome ? 'active' : ''}`} aria-pressed={o === outcome} onClick={() => setOutcome(o)}>
              {OUTCOME_NAMES[o]}
            </button>
          ))}
        </div>
        {series && (
          <select aria-label="Forecast" value={series.forecast} onChange={(e) => setForecast(e.target.value as Forecast)}>
            {forOutcome.map((c) => (
              <option key={c.forecast} value={c.forecast}>
                {FORECAST_NAMES[c.forecast]}
              </option>
            ))}
          </select>
        )}
      </div>
      {series && <CalibrationChart series={series} />}
    </section>
  )
}

function HalfTimeCard({ report }: { report: BacktestReport }) {
  const board = report.half_time
  const withoutTotal = Object.values(board.without_total).reduce((sum, n) => sum + n, 0)
  return (
    <section className="card">
      <h2>In-play, checked at half-time</h2>
      <p className="lab-sentence">{leadersSentence(report)}</p>
      <p className="hint">
        The real half-time score goes in, and the full-time result is predicted with the same in-play code the app uses.
        Here the naive guess is how often each result followed that half-time lead in earlier matches. These numbers never
        include the adjustment for who is ahead, even if the app has it switched on.
      </p>
      <ScoreTable board={board} />
      {board.leaders.length > 0 && (
        <>
          <h3>Teams leading at half-time</h3>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Forecast</th>
                  <th>Average chance given</th>
                  <th>They won</th>
                  <th>Difference (percentage points)</th>
                </tr>
              </thead>
              <tbody>
                {board.leaders.map((l) => (
                  <tr key={l.forecast}>
                    <td>{FORECAST_NAMES[l.forecast]}</td>
                    <td>{percent(l.predicted, 1)}</td>
                    <td>{intervalText(l.won, (n) => percent(n, 1))}</td>
                    <td>{intervalText(l.difference, (n) => signed(n * 100, 1))}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="footnote">
            {board.leaders[0].count.toLocaleString()} matches with a leader at half-time. Above 0 = overrated.
            {withoutTotal > 0 && ` ${withoutTotal} sets of odds had no usable over/under, so their goals come from 1X2 alone.`}
          </p>
        </>
      )}
    </section>
  )
}

function ConfidenceCard({ report }: { report: BacktestReport }) {
  return (
    <section className="card">
      <h2>Teams with few matches</h2>
      <p className="lab-sentence">{confidenceSentence(report)}</p>
      <p className="hint">
        A team is low confidence under 20 weighted matches, the limit the app uses. {report.new_team_matches}{' '}
        {report.new_team_matches === 1 ? 'match' : 'matches'} had a team with no earlier match at all, predicted as league
        average. Every match counts here, because no odds are needed.
      </p>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Goals per match</th>
              <th>Predicted</th>
              <th>Actual</th>
              <th>Difference (95% interval)</th>
            </tr>
          </thead>
          <tbody>
            {report.confidence.flatMap((c) =>
              c.groups.flatMap((g) =>
                (['scored', 'conceded'] as const).map((what) => (
                  <tr key={`${c.forecast}-${g.group}-${what}`}>
                    <td>
                      {g.group === 'low' ? 'Low-confidence teams' : 'Other teams'}, {what}
                      <span className="cell-sub">{FORECAST_NAMES[c.forecast]}</span>
                    </td>
                    <td>{g.goals[what].predicted.toFixed(2)}</td>
                    <td>{g.goals[what].actual.toFixed(2)}</td>
                    <td>{intervalText(g.goals[what].difference, (n) => signed(n, 2))}</td>
                  </tr>
                )),
              ),
            )}
          </tbody>
        </table>
      </div>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Match result</th>
              <th>Matches</th>
              <th>Log loss</th>
              <th>Naive log loss</th>
              <th>Model − naive (95% interval)</th>
            </tr>
          </thead>
          <tbody>
            {report.confidence.flatMap((c) =>
              c.groups.map((g) => (
                <tr key={`${c.forecast}-${g.group}`}>
                  <td>
                    {g.group === 'low' ? 'With a low-confidence team' : 'Both teams above the limit'}
                    <span className="cell-sub">{FORECAST_NAMES[c.forecast]}</span>
                  </td>
                  <td>{g.matches.toLocaleString()}</td>
                  <td>{g.log_loss.toFixed(4)}</td>
                  <td>{g.naive_log_loss.toFixed(4)}</td>
                  <td>{intervalText(g.versus_naive)}</td>
                </tr>
              )),
            )}
          </tbody>
        </table>
      </div>
    </section>
  )
}

function TunedCard({ part, decision }: { part: ExamPart; decision: ExamResults['decision'] }) {
  const t = part.tuned_versus_today
  return (
    <section className="card">
      <h2>Tuned settings against the original ones</h2>
      <p className="lab-sentence">{decisionSentence(t, decision)}</p>
      {t && (
        <>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Log loss</th>
                  <th>Original settings</th>
                  <th>Tuned</th>
                  <th>Tuned − original (95% interval)</th>
                  <th>Tuned is</th>
                </tr>
              </thead>
              <tbody>
                {([['Match result', t.result], ['Over/under 2.5', t.over_under]] as const).map(([name, c]) => (
                  <tr key={name}>
                    <td>{name}</td>
                    <td>{c.today_log_loss.toFixed(4)}</td>
                    <td>{c.tuned_log_loss.toFixed(4)}</td>
                    <td>{intervalText(c.log_loss)}</td>
                    <td>{VERDICTS[c.verdict]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="footnote">
            All {t.count.toLocaleString()} matches, since this needs no odds. The rule was fixed before the exam was run:
            switch only if match results are clearly better (the whole interval is below 0) and over/under 2.5 isn’t
            clearly worse (its whole interval isn’t above 0). The app’s settings don’t change by themselves. Original
            settings: what the app used when this backtest was built.
          </p>
        </>
      )}
    </section>
  )
}

interface InPlayCardProps {
  comparison: InPlayComparison
  decided: InPlayDecision | null // null for the newer seasons
  settings: ExamResults['decision']
}

function InPlayCard({ comparison, decided, settings }: InPlayCardProps) {
  return (
    <section className="card">
      <h2>In-play: adjusting for who is ahead</h2>
      <p className="lab-sentence">{inPlaySentence(decided)}</p>
      <p className="hint">
        The adjustment gives trailing teams more of the remaining goals, and level and leading teams fewer. Here every
        half-time forecast is made twice, without and with it. Only half-time is tested, so other minutes stay an
        assumption.
      </p>
      {comparison.rows.length === 0 ? (
        <p className="muted">{droppedText(comparison.dropped)}</p>
      ) : (
        <>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Forecast</th>
                  <th>Log loss without</th>
                  <th>With</th>
                  <th>With − without (95% interval)</th>
                  <th>With it is</th>
                  {decided && <th>Passes</th>}
                </tr>
              </thead>
              <tbody>
                {comparison.rows.map((r) => (
                  <tr key={r.forecast}>
                    <td>
                      {FORECAST_NAMES[r.forecast]}
                      {decided?.voters.includes(r.forecast) && <span className="cell-sub">votes</span>}
                    </td>
                    <td>{r.log_loss_without.toFixed(4)}</td>
                    <td>{r.log_loss_with.toFixed(4)}</td>
                    <td>{intervalText(r.log_loss)}</td>
                    <td>{VERDICTS[r.verdict]}</td>
                    {decided && <td>{decided.passed[r.forecast] ? 'yes' : 'no'}</td>}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <h3>Teams leading at half-time</h3>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Forecast</th>
                  <th>They won</th>
                  <th>Chance given without</th>
                  <th>With</th>
                  <th>Off by, without (points)</th>
                  <th>With</th>
                  <th>Closer with it</th>
                </tr>
              </thead>
              <tbody>
                {comparison.rows.map(
                  (r) =>
                    r.leaders && (
                      <tr key={r.forecast}>
                        <td>{FORECAST_NAMES[r.forecast]}</td>
                        <td>{percent(r.leaders.won.value ?? 0, 1)}</td>
                        <td>{percent(r.leaders.without.predicted, 1)}</td>
                        <td>{percent(r.leaders.with.predicted, 1)}</td>
                        <td>{intervalText(r.leaders.without.difference, (n) => signed(n * 100, 1))}</td>
                        <td>{intervalText(r.leaders.with.difference, (n) => signed(n * 100, 1))}</td>
                        <td>{r.leaders.closer ? 'yes' : 'no'}</td>
                      </tr>
                    ),
                )}
              </tbody>
            </table>
          </div>
          <p className="footnote">
            {comparison.count.toLocaleString()} matches, the same for every row. {droppedText(comparison.dropped)}
            {decided && (
              <>
                {' '}
                The rule was fixed before the exam was run. The settings are decided first; then the goals model the app
                will use ({settings === 'switch' ? 'tuned' : 'original settings'}) and Pinnacle vote. Turn it on only if, for
                both, the leaders’ average chance gets closer to the share that won and the log loss isn’t clearly worse (its
                whole interval isn’t above 0). The app doesn’t switch it on by itself.
              </>
            )}
          </p>
        </>
      )}
    </section>
  )
}

function TuningCard({ tuning, app }: { tuning: TuningResults; app: ModelSettings }) {
  const warning = edgeWarning(tuning)
  return (
    <section className="card">
      <h2>Settings grid</h2>
      <p className="lab-sentence">{tuningSentence(tuning, app)}</p>
      <p className="hint">
        Match-result log loss on all {tuning.count.toLocaleString()} matches of {seasonRange(tuning.report.seasons)}. A darker
        cell is a better score. Half-life: after this many days a match counts half. Prior SD: how far a team’s rating may
        move from average on little evidence.
      </p>
      {warning && <p className="note bad">{warning}</p>}
      <SettingsGrid tuning={tuning} app={app} />
      <p className="footnote">These seasons include matches played in empty stadiums, which may pull the best settings a little.</p>
    </section>
  )
}

function RunsCard({ runs }: { runs: ExamRun[] }) {
  return (
    <section className="card">
      <h2>Every exam run</h2>
      <p className="lab-sentence">
        {runs.length === 1 ? 'The exam has been started once.' : `The exam has been started ${runs.length} times.`}
      </p>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Started</th>
              <th>Tuned settings</th>
              <th>Code version</th>
              <th>Notes</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((r) => (
              <tr key={r.started_at}>
                <td>{new Date(r.started_at).toLocaleString()}</td>
                <td>{settingsText(r.settings.tuned)}</td>
                <td>
                  {r.code.commit ?? 'unknown'}
                  {r.code.uncommitted_changes && <span className="cell-sub">with uncommitted changes</span>}
                </td>
                <td>
                  {[r.different_settings && 'different settings', r.finished_at === null && 'didn’t finish']
                    .filter(Boolean)
                    .join(', ') || '–'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}
