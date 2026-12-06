import { useEffect, useRef } from 'react'

import { pct } from '../lib/format.js'

export default function CandidateList({ candidates, selectedId, scrollKey, onSelect }) {
  const listRef = useRef(null)
  const rows = useRef(new Map())

  useEffect(() => {
    if (!scrollKey || !selectedId) return
    const list = listRef.current
    const row = rows.current.get(selectedId)
    if (!list || !row) return
    const top = row.offsetTop - list.offsetTop - (list.clientHeight - row.offsetHeight) / 2
    list.scrollTo({ top: Math.max(0, top), behavior: 'smooth' })
  }, [scrollKey, selectedId])

  return (
    <ol className="candidates" ref={listRef}>
      {candidates.map((c, i) => {
        const sim = Number(c.similarity)
        const active = c.id === selectedId
        return (
          <li
            key={c.id}
            ref={(el) => (el ? rows.current.set(c.id, el) : rows.current.delete(c.id))}
            className={`candidate ${active ? 'is-active' : ''}`}
          >
            <button type="button" className="candidate__btn" aria-pressed={active} onClick={() => onSelect(active ? null : c.id)}>
              <span className="mono-sm candidate__rank">{String(i + 1).padStart(2, '0')}</span>
              <span className="candidate__main">
                <span className="candidate__prompt">{c.prompt}</span>
                <span className="candidate__meta">
                  <span className="label">SOURCE</span>
                  <span className="mono-sm">{c.source}</span>
                </span>
              </span>
              <span className="candidate__sim">
                <span className="label">SIMILARITY</span>
                <span className="mono-sm candidate__pct">{pct(sim)}</span>
                <span className="bar bar--thin" aria-hidden="true">
                  <span className="bar__fill" style={{ width: `${Math.max(0, Math.min(1, sim)) * 100}%` }} />
                </span>
              </span>
            </button>
          </li>
        )
      })}
    </ol>
  )
}
