import { useEffect, useState } from 'react'

import { formatClock } from '../lib/format.js'

const STAGES = ['Finding visual matches', 'Describing the image', 'Building the prompt']

export default function LoadingState({ previewUrl, filename, onCancel }) {
  const [elapsed, setElapsed] = useState(0)
  useEffect(() => {
    const t0 = Date.now()
    const id = setInterval(() => setElapsed(Math.floor((Date.now() - t0) / 1000)), 1000)
    return () => clearInterval(id)
  }, [])

  return (
    <section className="processing fade-in" aria-live="polite">
      <figure className="processing__image">
        <img src={previewUrl} alt={filename || 'Uploaded image'} />
        <figcaption className="mono-sm">{filename}</figcaption>
      </figure>
      <div className="processing__body">
        <span className="label">ANALYSIS IN PROGRESS</span>
        <h2 className="processing__title">Reading between the pixels.</h2>
        <p className="lede">PRISM is studying your image and looking for related prompts. This can take a moment.</p>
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
          <div>
            <dt className="label">ELAPSED</dt>
            <dd className="mono-sm">{formatClock(elapsed)}</dd>
          </div>
        </dl>
        <button type="button" className="btn btn--ghost" onClick={onCancel}>
          Cancel
        </button>
      </div>
    </section>
  )
}
