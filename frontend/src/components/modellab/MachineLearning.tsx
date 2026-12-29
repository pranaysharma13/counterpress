import type { MlChoice, MlResults, MlTest, MlTestRun } from '../../api'
import { useResource } from '../../useResource'
import { codeMayHaveChanged, intervalText, seasonName, seasonRange } from './labText'
import { DifferenceTable, LossTable, TestTables } from './MlTables'
import {
  candidateText,
  choiceSentence,
  learned,
  leftOutText,
  MARKET_NAMES,
  MARKETS,
  mlEdgeWarnings,
  ML_NAMES,
  sameCandidate,
  testDetails,
  testSentence,
} from './mlText'

/** Do shots predict goals better than past scores? What `python -m scripts.ml` saved. */
export default function MachineLearning() {
  const { data, error } = useResource<MlResults>('/api/model-lab/machine-learning')
  return (
    <>
      <section className="card" id="machine-learning">
        <h2>Machine learning: do shots predict goals better?</h2>
        <p className="hint">
          A second model that also looks at shots, shots on target and corners. The app uses the regression with shots
          wherever a match’s source is “Model”, once <code>python -m scripts.train_ml</code> has been run. Without that, or for a
          league without shots in its files, it uses the goals model and says so next to the match.
        </p>
        {error && <p className="error banner">{error}</p>}
        {!data && !error && <p className="muted">Loading…</p>}
        {data && <Status results={data} />}
      </section>
      {data?.test && <TestCard test={data.test} />}
      {data?.choice && <ChoiceCard choice={data.choice} />}
      {data && data.test_runs.length > 0 && <TestRunsCard runs={data.test_runs} />}
    </>
  )
}

/** Where things stand, and anything that makes the test weaker than it looks. */
function Status({ results }: { results: MlResults }) {
  const { choice, test, test_runs: runs } = results
  const last = runs[runs.length - 1]
  return (
    <>
      {!choice && (
        <div className="note">
          <strong>No model has been chosen yet.</strong> From the <code>backend/</code> folder, with the match data imported:
          <pre>python -m scripts.ml choose</pre>
        </div>
      )}
      {choice && runs.length === 0 && (
        <p className="note">
          <strong>A model has been chosen but not tested.</strong> Its scores below are flattering, because the same matches
          picked it. The honest test can be run only once: <code>python -m scripts.ml test</code>
        </p>
      )}
      {last && last.finished_at === null && (
        <p className="note bad">
          <strong>The last test run stopped before the end, so it saved no results.</strong> That doesn’t use up the test:{' '}
          <code>python -m scripts.ml test</code> scores the same matches again.
          {test && ' The results below are from an earlier run.'}
        </p>
      )}
      {runs.some((r) => r.different_settings) && (
        <p className="note bad">
          <strong>The test was run again with different settings.</strong> That makes it a weaker test: settings can end up
          chosen because they did well on it.
        </p>
      )}
      {runs.some((r) => r.different_matches) && (
        <p className="note bad">
          <strong>The test was run again although the files no longer held the same matches.</strong>
        </p>
      )}
      {codeMayHaveChanged(runs) && (
        <p className="note bad">
          The code changed, or may have changed, between test runs. If the change touched the model, the later run was a second
          look at the test.
        </p>
      )}
      {choice && test && !sameCandidate(choice.chosen, test.chosen) && (
        <p className="note">
          A different model has been chosen since the test. The test below is of the earlier one: {candidateText(test.chosen)}.
        </p>
      )}
    </>
  )
}

function TestCard({ test }: { test: MlTest }) {
  const seasons = Object.keys(test.seasons).sort()
  const { kind } = test.chosen
  return (
    <>
      <section className="card">
        <h2>The test · {seasonRange(seasons)}</h2>
        <p className="lab-sentence">{testSentence(test)}</p>
        {testDetails(test).map((line) => (
          <p key={line}>{line}</p>
        ))}
        <p className="hint">
          {test.every_match.result.count.toLocaleString()} matches, the last one on {test.last_match}.
        </p>
        <TestTables part={test} chosen={kind} decides />
        <p className="footnote">
          The rule was fixed before the test was run: switch only if match results are clearly better than the goals model’s
          (the whole interval is below 0) and over/under 2.5 isn’t clearly worse (its whole interval isn’t above 0). The other
          differences are for information.
          {test.decision === 'keep' && ' “Keep” means that no clear gain was shown, not that shots don’t help.'}
        </p>
        <details className="lab-details" open>
          <summary>What to keep in mind</summary>
          <ul>
            <li>These matches are used up. A fair test of the next change needs later ones.</li>
            <li>
              They weren’t fully untouched: the backtest had already scored the goals model on them, and their average numbers
              of shots had been looked at.
            </li>
            <li>Closing odds know the line-ups and late news. The models don’t.</li>
            <li>
              Only forecasts from before kick-off were tested. In play, the app combines this model with its adjustment for who
              is ahead, and that combination hasn’t been tested.
            </li>
            <li>
              The test rates the teams again before every match day and trains again every month. The app is only as current as
              your last import, refit and training, so real use will be a little worse.
            </li>
          </ul>
        </details>
      </section>
      {seasons.length > 1 &&
        seasons.map((season) => (
          <section className="card" key={season}>
            <h2>{seasonName(season)} only · for information</h2>
            <p className="hint">
              Part of the test above. One season has fewer matches, so its intervals are wider, and it decides nothing.
            </p>
            <TestTables part={test.seasons[season]} chosen={kind} decides={false} />
          </section>
        ))}
    </>
  )
}

function ChoiceCard({ choice }: { choice: MlChoice }) {
  const { comparison } = choice
  return (
    <section className="card">
      <h2>How the model was chosen · {seasonRange(choice.seasons)}</h2>
      <p className="note bad">
        <strong>These scores are flattering.</strong> The same matches picked the models and scored them. Only the test is an
        honest score.
      </p>
      <p className="lab-sentence">{choiceSentence(choice)}</p>
      {mlEdgeWarnings(choice).map((text) => (
        <p className="note" key={text}>
          {text}
        </p>
      ))}
      <h3>The best of each kind</h3>
      <LossTable comparison={comparison} names={['goals_model', 'no_shots', 'regression', 'boosting', 'pinnacle']} />
      <DifferenceTable
        rows={[
          { comparison, forecast: 'regression', versus: 'no_shots' },
          { comparison, forecast: 'boosting', versus: 'regression' },
          { comparison, forecast: choice.chosen.kind, versus: 'goals_model' },
          { comparison, forecast: choice.chosen.kind, versus: 'pinnacle' },
        ]}
      />
      <p className="footnote">
        On matches with complete Pinnacle odds. {leftOutText(comparison)}{' '}
        Boosting had to be clearly better than the regression to be chosen, on both scores added up and on every match. The
        difference was {intervalText(choice.boosting_versus_regression)}.
      </p>

      <h3>What the regression with shots learned</h3>
      <p className="hint">From its last month of training. Each line is with everything else the same.</p>
      <ul className="lab-list">
        {learned(choice.weights).map((line) => (
          <li key={line}>{line}</li>
        ))}
      </ul>
      <p className="footnote">
        Shots, shots on target and corners rise and fall together, so the split between them is shaky. The line with all three
        is the one to trust.
      </p>

      <details className="lab-details">
        <summary>All {choice.candidates.length} settings that were tried</summary>
        <p className="hint">
          On all {choice.count.toLocaleString()} matches. The lowest sum is the best. Half-life: after this many days a match’s
          shots count half. Strength: how hard the weights are pulled towards 0.
        </p>
        <div className="table-scroll ml-table">
          <table>
            <thead>
              <tr>
                <th>Log loss, lower is better</th>
                {MARKETS.map((m) => (
                  <th key={m}>{MARKET_NAMES[m]}</th>
                ))}
                <th>Sum</th>
              </tr>
            </thead>
            <tbody>
              {choice.candidates.map((c) => (
                <tr key={candidateText(c)} className={c.best_of_kind ? 'lab-best' : ''}>
                  <td>
                    {candidateText(c)}
                    {c.best_of_kind && (
                      <span className="cell-sub">{sameCandidate(c, choice.chosen) ? 'chosen' : 'best of its kind'}</span>
                    )}
                  </td>
                  <td>{c.result.toFixed(4)}</td>
                  <td>{c.over_under.toFixed(4)}</td>
                  <td>{c.total.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  )
}

function TestRunsCard({ runs }: { runs: MlTestRun[] }) {
  return (
    <section className="card">
      <h2>Every test run</h2>
      <p className="lab-sentence">
        {runs.length === 1 ? 'The test has been started once.' : `The test has been started ${runs.length} times.`}
      </p>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Started</th>
              <th>Model</th>
              <th>Code version</th>
              <th>Notes</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((r) => (
              <tr key={r.started_at}>
                <td>{new Date(r.started_at).toLocaleString()}</td>
                <td>
                  {ML_NAMES[r.settings.chosen.kind]}
                  <span className="cell-sub">{candidateText(r.settings.chosen).split(', ').slice(1).join(', ')}</span>
                </td>
                <td>
                  {r.code.commit ?? 'unknown'}
                  {r.code.uncommitted_changes && <span className="cell-sub">with uncommitted changes</span>}
                </td>
                <td>
                  {[
                    r.different_settings && 'different settings',
                    r.different_matches && 'different matches',
                    r.finished_at === null && 'didn’t finish',
                  ]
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
