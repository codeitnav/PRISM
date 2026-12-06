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
      </figure>
      <div className="processing__body">
        <span className="label">PRISM ENGINE · PROCESSING</span>
        <div className="processing__head">
          <span className="spinner" aria-hidden="true" />
          <h2>Reconstructing your prompt</h2>
        </div>
        <p className="lede">
          Retrieving visual neighbours, generating captions, and analysing image characteristics...
        </p>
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
