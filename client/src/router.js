import { useEffect, useState } from 'react'

export function navigate(to, { replace = false } = {}) {
  if (replace) window.history.replaceState(null, '', to)
  else window.history.pushState(null, '', to)
  window.dispatchEvent(new Event('navigate'))
  window.scrollTo(0, 0)
}

export function usePath() {
  const [path, setPath] = useState(window.location.pathname)
  useEffect(() => {
    const sync = () => setPath(window.location.pathname)
    window.addEventListener('popstate', sync)
    window.addEventListener('navigate', sync)
    return () => {
      window.removeEventListener('popstate', sync)
      window.removeEventListener('navigate', sync)
    }
  }, [])
  return path
}
