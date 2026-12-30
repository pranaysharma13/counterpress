import type { GoalModels } from '../../api'
import { day, describeFit } from './probabilityText'

const TRAIN = <code>python -m scripts.train_ml</code>

/** What the model learned from and up to which results, and a reminder when training is due. */
export default function ModelStatus({ models }: { models: GoalModels }) {
  const { training } = models
  const fitted = models.models
  if (fitted.length === 0) {
    return <p className="muted">Model: not fitted yet. Import the match data (see the README), then fit it.</p>
  }
  return (
    <div className="model-status">
      {training === null ? (
        <p className="note">
          <strong>The shots model hasn&apos;t been trained yet</strong>, so matches without Pinnacle odds use the goals model.
          Run {TRAIN} in the backend folder. It takes a few minutes.
        </p>
      ) : (
        <p className="muted">
          Shots model: trained {day(training.trained_at)} on {training.match_count.toLocaleString()} matches before{' '}
          {day(training.trained_before)}, the last one on {day(training.last_match)}.
        </p>
      )}
      {training !== null && training.new_matches > 0 && (
        <p className="note">
          <strong>Training is due:</strong> {training.new_matches.toLocaleString()} new{' '}
          {training.new_matches === 1 ? 'match' : 'matches'} to learn from. Run {TRAIN} in the backend folder.
        </p>
      )}
      <ul className="muted">
        {fitted.map((m) => (
          // Untrained, the note above already says it for every league.
          <li key={m.league}>
            {describeFit(m)}
            {training !== null && m.fallback && ' (uses the goals model)'}
          </li>
        ))}
      </ul>
    </div>
  )
}
