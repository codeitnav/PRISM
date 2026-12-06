import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { reconstruct } from '../api.js'
import { ArrowIcon } from '../components/Icons.jsx'
import ImageUploader from '../components/ImageUploader.jsx'
import LoadingState from '../components/LoadingState.jsx'
import StatusBanner from '../components/StatusBanner.jsx'
import PipelinePanel from '../components/PipelinePanel.jsx'
import Showcase from '../components/Showcase.jsx'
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
      <main className="page">
        <LoadingState previewUrl={previewUrl} filename={file?.name} mode={mode} onCancel={cancel} />
      </main>
    )
  }

  const retryable = error && error.kind !== 'validation'

  return (
    <main className="page">
      <section className="hero">
        <div className="hero__title">
          <span className="label eyebrow">VISUAL INTELLIGENCE / IMAGE ANALYSIS</span>
          <h1>
            Every image has a story.
            <br />
            Find the prompt behind it.
          </h1>
        </div>
        <div className="hero__aside">
          <p className="lede">
            Reverse-engineer AI-generated images through visual embeddings, semantic retrieval, and structured prompt
            reconstruction.
          </p>
          <p className="mono-sm hero__meta">CLIP EMBEDDINGS · DIFFUSIONDB · MULTIMODAL ANALYSIS</p>
        </div>
      </section>

      <section className="workspace">
        <div className="workspace__main">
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

          <div className="actions">
            <span className="chip">
              <span className="dot is-on" />
              <span className="label">IMAGE MODE</span>
            </span>
            <button type="button" className="btn btn--primary btn--lg" disabled={!file} onClick={submit}>
              Reconstruct prompt <ArrowIcon />
            </button>
          </div>

          <p className="notice">Image analysis available · Text reconstruction coming soon</p>
        </div>
        <PipelinePanel />
      </section>

      <Showcase />
    </main>
  )
}
