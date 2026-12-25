import type { ProbabilityBlock } from '../../api'
import { useNow } from '../../useNow'
import { enteredAgo, whenText } from './liveText'

/** The score in use for every match under way. Shown by the worst and best case, which depend on it. */
export default function LiveScores({ block }: { block: ProbabilityBlock }) {
  const now = useNow(10_000)
  const matches = block.matches.filter((m) => m.live !== null)
  if (matches.length === 0) return null
  return (
    <ul className="live-scores note">
      {matches.map(
        ({ match_id, home_team, away_team, live }) =>
          live && (
            <li key={match_id}>
              <strong>
                {home_team} {live.home_goals}-{live.away_goals} {away_team}
              </strong>{' '}
              {whenText(live)}, {enteredAgo(live.entered_at, now)}. Final scores below
              this are left out.
              {live.freshness === 'expired' && ' Too old for probabilities: enter it again.'}
            </li>
          ),
      )}
    </ul>
  )
}
