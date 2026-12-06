import { useEffect, useState } from 'react'

import { getStatus } from '../api.js'

export function useMode() {
  const [state, setState] = useState({ mode: null, online: null })
  useEffect(() => {
    const ctrl = new AbortController()
    getStatus(ctrl.signal)
      .then((s) => setState({ mode: s.decomposer_mode, online: s.ml === 'up' }))
      .catch((err) => {
        if (err.name !== 'AbortError') setState({ mode: null, online: false })
      })
    return () => ctrl.abort()
  }, [])
  return state
}
