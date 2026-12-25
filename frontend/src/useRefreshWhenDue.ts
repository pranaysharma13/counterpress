import { useEffect, useEffectEvent } from 'react'
import type { ProbabilityBlock } from './api'

// Browsers can't time more than about 24 days, and an extra refresh does no harm.
const LONGEST_WAIT_S = 12 * 3600
// Just past the limit, so the backend is sure to see it as crossed.
const MARGIN_MS = 200

/**
 * Some answers change just because time passes: a live score gets too old, or a match kicks off.
 * The backend says when that happens next; this asks again at that moment.
 */
export function useRefreshWhenDue(block: ProbabilityBlock | null, refresh: () => void) {
  const onDue = useEffectEvent(refresh)

  useEffect(() => {
    if (!block || block.refresh_in_seconds === null) return
    const wait = Math.min(block.refresh_in_seconds, LONGEST_WAIT_S) * 1000 + MARGIN_MS
    const due = Date.now() + wait
    let done = false
    const fire = () => {
      if (done) return
      done = true
      onDue()
    }
    const timer = setTimeout(fire, wait)
    // Timers stop while a laptop sleeps, and slow down in background tabs: check on coming back.
    const onReturn = () => {
      if (document.visibilityState === 'visible' && Date.now() >= due) fire()
    }
    document.addEventListener('visibilitychange', onReturn)
    window.addEventListener('focus', onReturn)
    return () => {
      done = true
      clearTimeout(timer)
      document.removeEventListener('visibilitychange', onReturn)
      window.removeEventListener('focus', onReturn)
    }
  }, [block])
}
