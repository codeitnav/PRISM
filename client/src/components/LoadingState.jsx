import { useEffect, useState } from 'react'

import { formatClock, modeLabel } from '../lib/format.js'

const STAGES = ['Visual retrieval', 'Image captioning', 'Prompt decomposition']

export default function LoadingState({ previewUrl, filename, mode, onCancel }) {
  const [elapsed, setElapsed] = useState(0)
  useEffect(() => {
    const t0 = Date.now()
    const id = setInterval(() => setElapsed(Math.floor((Date.now() - t0) / 1000)), 1000)
    return () => clearInterval(id)
  }, [])

  const label = modeLabel(mode)
  const hint =
    mode === 'lora'
      ? 'The LoRA model runs on CPU here and can take several minutes.'
      : mode === 'fast'
        ? 'Fast mode usually finishes within a few seconds.'
        : null

  return (
    <section className="processing fade-in" aria-live="polite">
      <figure className="processing__image">
        <img src={previewUrl} alt={filename || 'Uploaded image'} />
        <figcaption className="mono-sm">{filename}</figcaption>
      </figure>
      <div className="processing__body">
        <span className="label">PRISM ENGINE · PROCESSING</span>
        <h2 className="processing__title">Reading between the pixels.</h2>
        <p className="lede">PRISM is analysing visual features and retrieving semantically related prompts.</p>
        <div className="indeterminate" role="progressbar" aria-label="Processing" />
        <ol className="stages">
          {STAGES.map((s, i) => (
            <li key={s}>
              <span className="mono-sm">0{i + 1}</span>
              <span>{s}</span>
            </li>
          ))}
        </ol>
        <dl className="processing__meta">
          {label && (
            <div>
              <dt className="label">MODEL MODE</dt>
              <dd className="mono-sm">{label}</dd>
            </div>
          )}
          <div>
            <dt className="label">ELAPSED</dt>
            <dd className="mono-sm">{formatClock(elapsed)}</dd>
          </div>
        </dl>
        {hint && <p className="muted">{hint}</p>}
        <button type="button" className="btn btn--ghost" onClick={onCancel}>
          Cancel
        </button>
      </div>
    </section>
  )
}
