import { useEffect, useState } from 'react'

import { pct } from '../lib/format.js'
import Collapse from './Collapse.jsx'

const COMPONENTS = [
  {
    key: 'cos_sim',
    title: 'CLIP Similarity',
    desc: 'Measures the similarity between the image embedding and the reconstructed text representation.',
  },
  {
    key: 'retrieval_margin',
    title: 'Retrieval Margin',
    desc: 'Measures the separation between the strongest retrieval match and competing matches.',
  },
  {
    key: 'component_agreement',
    title: 'Component Agreement',
    desc: 'Measures how consistently the retrieved neighbours support the reconstructed components.',
  },
]

const clamp = (v) => Math.max(0, Math.min(1, v))

function tone(score) {
  if (score < 0.4) return 'low'
  if (score < 0.65) return 'mid'
  return 'high'
}

function useAnimatedWidth(target) {
  const [w, setW] = useState(0)
  useEffect(() => {
    const id = requestAnimationFrame(() => setW(target))
    return () => cancelAnimationFrame(id)
  }, [target])
  return w
}

function Bar({ value, tone: t }) {
  const w = useAnimatedWidth(Number.isFinite(value) ? clamp(value) : 0)
  return (
    <div className="bar" aria-hidden="true">
      <div className={`bar__fill ${t ? `bar__fill--${t}` : ''}`} style={{ width: `${w * 100}%` }} />
    </div>
  )
}

export default function ConfidenceMeter({ confidence }) {
  const score = clamp(Number(confidence.score) || 0)
  const t = tone(score)
  const comps = confidence.components || {}
  const w = confidence.weights

  return (
    <section className="card confidence rise-in" aria-labelledby="confidence-heading">
      <header className="card__head confidence__head">
        <div>
          <h2 id="confidence-heading">Reconstruction confidence</h2>
          <span className="label">HEURISTIC SCORE</span>
        </div>
        <p className={`confidence__score confidence__score--${t}`}>{Math.round(score * 100)}%</p>
      </header>

      <div className="confidence__bar" role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(score * 100)}>
        <Bar value={score} tone={t} />
      </div>
      <p className="muted confidence__note">
        This score is a heuristic estimate based on image-text similarity, retrieval separation, and agreement between
        retrieved candidates.
      </p>

      <Collapse title="View confidence breakdown">
        <ul className="breakdown">
          {COMPONENTS.map(({ key, title, desc }) => {
            const v = comps[key]
            const has = Number.isFinite(v)
            return (
              <li key={key} className="breakdown__row">
                <div className="breakdown__top">
                  <span className="breakdown__title">{title}</span>
                  <span className="mono-sm breakdown__value">{has ? v.toFixed(3) : 'N/A'}</span>
                </div>
                <Bar value={has ? v : 0} />
                <p className="muted">{desc}</p>
                <span className="label">{key}</span>
              </li>
            )
          })}
        </ul>
        {w && (
          <p className="mono-sm breakdown__weights">
            WEIGHTS · CLIP {pct(w.alpha, 0)} · MARGIN {pct(w.beta, 0)} · AGREEMENT {pct(w.gamma, 0)}
          </p>
        )}
      </Collapse>
    </section>
  )
}
