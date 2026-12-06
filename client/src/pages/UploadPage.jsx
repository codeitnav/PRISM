import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { reconstruct } from '../api.js'
import ImageUploader from '../components/ImageUploader.jsx'
import LoadingState from '../components/LoadingState.jsx'
import StatusBanner from '../components/StatusBanner.jsx'
import WorkflowDiagram from '../components/WorkflowDiagram.jsx'
import { navigate } from '../router.js'

export default function UploadPage({ mode }) {
  const [file, setFile] = useState(null)
  const [phase, setPhase] = useState('idle')
  const [error, setError] = useState(null)
  const inflight = useRef(null)

  useEffect(() => () => inflight.current?.abort(), [])

  const previewUrl = useMemo(() => (file ? URL.createObjectURL(file) : null), [file])
  useEffect(() => () => previewUrl && URL.revokeObjectURL(previewUrl), [previewUrl])

  const select = (f) => {
    setFile(f)
    setError(null)
  }

  const clear = () => {
    setFile(null)
    setError(null)
  }

  const submit = useCallback(async () => {
    if (!file || inflight.current) return
    const ctrl = new AbortController()
    inflight.current = ctrl
    setError(null)
    setPhase('processing')
    try {
      const result = await reconstruct(file, ctrl.signal)
      navigate(`/result/${result.id}`)
    } catch (err) {
      if (err.name === 'AbortError') return
      setError(err)
      setPhase('idle')
    } finally {
      inflight.current = null
    }
  }, [file])

  const cancel = () => {
    inflight.current?.abort()
    inflight.current = null
    setPhase('idle')
  }

  if (phase === 'processing') {
    return (
      <main className="page page--narrow">
        <LoadingState previewUrl={previewUrl} filename={file?.name} mode={mode} onCancel={cancel} />
      </main>
    )
  }

  const retryable = error && error.kind !== 'validation'

  return (
    <main className="page page--narrow">
      <section className="intro">
        <span className="label eyebrow">VISUAL INTELLIGENCE / 001</span>
        <h1>Discover the prompt behind the image.</h1>
        <p className="lede">
          Upload an AI-generated image. PRISM analyses its visual features, retrieves similar generation prompts, and
          reconstructs a structured description of how it may have been created.
        </p>
      </section>

      <section className="workspace">
        <div className="workspace__main">
          <div className="tabs" role="tablist" aria-label="Input type">
            <button type="button" role="tab" aria-selected="true" className="tab is-active">
              Image
            </button>
            <button type="button" role="tab" aria-selected="false" className="tab" disabled>
              Text <span className="label tab__soon">COMING SOON</span>
            </button>
          </div>

          <ImageUploader file={file} previewUrl={previewUrl} onSelect={select} onClear={clear} />

          {error && (
            <StatusBanner
              variant="error"
              action={
                retryable ? (
                  <button type="button" className="btn btn--ghost btn--sm" onClick={submit}>
                    Retry
                  </button>
                ) : null
              }
            >
              {error.message}
            </StatusBanner>
          )}

          <button type="button" className="btn btn--primary btn--lg btn--block" disabled={!file} onClick={submit}>
            Reconstruct Prompt
          </button>

          <p className="notice">Image analysis is currently supported. Text-based reconstruction is coming soon.</p>
        </div>
        <WorkflowDiagram />
      </section>
    </main>
  )
}
