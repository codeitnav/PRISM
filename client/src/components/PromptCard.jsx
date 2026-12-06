import { useEffect, useRef, useState } from 'react'

import { buildPrompt } from '../lib/format.js'
import { CheckIcon, CopyIcon } from './Icons.jsx'

const FIELDS = [
  ['style', 'STYLE'],
  ['medium', 'MEDIUM'],
  ['lighting', 'LIGHTING'],
  ['tone', 'TONE'],
]

export default function PromptCard({ fields }) {
  const [copied, setCopied] = useState(false)
  const timer = useRef(null)
  useEffect(() => () => clearTimeout(timer.current), [])

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(buildPrompt(fields))
    } catch {
      return
    }
    setCopied(true)
    clearTimeout(timer.current)
    timer.current = setTimeout(() => setCopied(false), 1800)
  }

  const present = FIELDS.filter(([key]) => fields[key])
  const modifiers = (fields.modifiers || []).filter(Boolean)
  const negatives = (fields.negative_constraints || []).filter(Boolean)

  return (
    <section className="card prompt-card rise-in" aria-labelledby="prompt-heading">
      <h2 id="prompt-heading" className="label">
        RECONSTRUCTED PROMPT
      </h2>
      <p className="prompt-card__subject">{fields.subject}</p>

      {(present.length > 0 || modifiers.length > 0) && (
        <dl className="fields">
          {present.map(([key, label]) => (
            <div key={key} className="fields__row">
              <dt className="label">{label}</dt>
              <dd>{fields[key]}</dd>
            </div>
          ))}
          {modifiers.length > 0 && (
            <div className="fields__row">
              <dt className="label">MODIFIERS</dt>
              <dd>
                <ul className="tags">
                  {modifiers.map((m, i) => (
                    <li key={`${m}-${i}`} className="tag">
                      {m}
                    </li>
                  ))}
                </ul>
              </dd>
            </div>
          )}
        </dl>
      )}

      {negatives.length > 0 && (
        <div className="negatives">
          <span className="label">NEGATIVE CONSTRAINTS</span>
          <p>{negatives.join(', ')}</p>
        </div>
      )}

      <button type="button" className={`btn btn--primary btn--lg prompt-card__copy ${copied ? 'is-done' : ''}`} onClick={copy}>
        {copied ? <CheckIcon /> : <CopyIcon />}
        <span aria-live="polite">{copied ? 'Copied!' : 'Copy reconstructed prompt'}</span>
      </button>
    </section>
  )
}
