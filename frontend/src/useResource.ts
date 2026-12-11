import { useCallback, useEffect, useState } from 'react'
import { apiCall } from './api'

interface State<T> {
  data: T | null
  error: string | null
}

/**
 * GET a resource when the component mounts, and again whenever `reload()` is called
 * (e.g. after saving or deleting something).
 */
export function useResource<T>(path: string) {
  const [state, setState] = useState<State<T>>({ data: null, error: null })
  const [version, setVersion] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    apiCall<T>('GET', path, undefined, controller.signal)
      .then((data) => setState({ data, error: null }))
      .catch((err: unknown) => {
        if (controller.signal.aborted) return
        setState((s) => ({ data: s.data, error: err instanceof Error ? err.message : String(err) }))
      })
    return () => controller.abort()
  }, [path, version])

  const reload = useCallback(() => setVersion((v) => v + 1), [])
  return { ...state, reload }
}
