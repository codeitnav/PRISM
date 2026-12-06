import { useId, useState } from 'react'

import { ChevronIcon } from './Icons.jsx'

export default function Collapse({ title, children }) {
  const [open, setOpen] = useState(false)
  const id = useId()
  return (
    <div className={`collapse ${open ? 'is-open' : ''}`}>
      <button
        type="button"
        className="collapse__toggle"
        aria-expanded={open}
        aria-controls={id}
        onClick={() => setOpen((o) => !o)}
      >
        <span>{title}</span>
        <ChevronIcon className="collapse__chevron" />
      </button>
      <div className="collapse__panel" id={id} role="region">
        <div className="collapse__inner">{children}</div>
      </div>
    </div>
  )
}
