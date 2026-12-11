import { useEffect, useState } from 'react'
import { apiRequest } from './api'

interface State<T> {
  key: string | null
  data: T | null
  error: string | null
}

/**
 * POST `body` to `path` whenever it changes, after a short pause (debounce),
 * so typing or dragging a slider doesn't fire a request on every keystroke.
 *
 * Pass `body = null` to skip the request (e.g. while the form is incomplete).
 * Outdated requests are cancelled, so an old response can never overwrite a newer one.
 */
export function useApi<T>(path: string, body: unknown, delayMs = 300) {
  // Comparing JSON strings lets React notice when the *content* of `body` changes.
  const bodyJson = body === null ? null : JSON.stringify(body)
  const key = bodyJson === null ? null : `${path} ${bodyJson}`

  const [state, setState] = useState<State<T>>({ key: null, data: null, error: null })

  useEffect(() => {
    if (bodyJson === null) return

    const controller = new AbortController()
    const requestKey = `${path} ${bodyJson}`
    const timer = setTimeout(() => {
      apiRequest<T>(path, JSON.parse(bodyJson), controller.signal)
        .then((data) => setState({ key: requestKey, data, error: null }))
        .catch((err: unknown) => {
          if (controller.signal.aborted) return // a newer request replaced this one
          setState({
            key: requestKey,
            data: null,
            error: err instanceof Error ? err.message : String(err),
          })
        })
    }, delayMs)

    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [path, bodyJson, delayMs])

  const isCurrent = key !== null && state.key === key
  return {
    // While a new request is pending, keep showing the last result so the UI doesn't flicker.
    data: key === null ? null : state.data,
    error: isCurrent ? state.error : null,
    loading: key !== null && !isCurrent,
  }
}
