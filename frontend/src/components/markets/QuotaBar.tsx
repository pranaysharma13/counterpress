import type { MarketsStatus } from '../../api'

interface Props {
  status: MarketsStatus | null
  error: string | null
}

/** The OddsPapi quota, always at the top of the Markets tab (or how to set up a key). */
export default function QuotaBar({ status, error }: Props) {
  if (error) return <p className="error banner">{error}</p>
  if (!status) return <p className="quota-bar muted">Checking OddsPapi…</p>

  if (!status.configured) {
    return (
      <div className="quota-bar note">
        <strong>Live prices aren&apos;t set up.</strong> {status.setup_hint} See &quot;Live prices (optional)&quot; in the
        README. Everything else in Counterpress works without it.
      </div>
    )
  }
  if (!status.quota) {
    return <p className="quota-bar note bad">OddsPapi: {status.error ?? 'quota unavailable.'}</p>
  }

  const q = status.quota
  const resets = new Date(q.resets_at).toLocaleDateString(undefined, { month: 'short', day: 'numeric' })
  return (
    <p className={`quota-bar note ${q.remaining - 1 < q.reserve ? 'bad' : ''}`}>
      <strong>
        OddsPapi: {q.remaining} of {q.limit} requests left
      </strong>{' '}
      this month (resets {resets}). Counterpress keeps the last {q.reserve} in reserve and never spends them.
    </p>
  )
}
