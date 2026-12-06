import { useEffect, useMemo, useState } from 'react'

import { getReconstruction, imageUrl } from '../api.js'
import CandidateList from '../components/CandidateList.jsx'
import ConfidenceMeter from '../components/ConfidenceMeter.jsx'
import { CheckIcon, LinkIcon, PlusIcon } from '../components/Icons.jsx'
import Link from '../components/Link.jsx'
import ImagePreview from '../components/ImagePreview.jsx'
import PromptCard from '../components/PromptCard.jsx'
import SimilarityGraph from '../components/SimilarityGraph.jsx'
import StatusBanner from '../components/StatusBanner.jsx'
import TimingDetails from '../components/TimingDetails.jsx'
import { formatMs, modeLabel, pct } from '../lib/format.js'

function useResult(id) {
  const [state, setState] = useState({ status: 'loading', data: null, error: null })
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    const ctrl = new AbortController()
    getReconstruction(id, ctrl.signal)
      .then((data) => setState({ status: 'ready', data, error: null }))
      .catch((error) => error.name !== 'AbortError' && setState({ status: 'error', data: null, error }))
    return () => ctrl.abort()
  }, [id, attempt])
  const retry = () => {
    setState({ status: 'loading', data: null, error: null })
    setAttempt((a) => a + 1)
  }
  return [state, retry]
}

function CopyLink() {
  const [done, setDone] = useState(false)
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(window.location.href)
    } catch {
      return
    }
    setDone(true)
    setTimeout(() => setDone(false), 1800)
  }
  return (
    <button type="button" className="btn btn--ghost" onClick={copy}>
      {done ? <CheckIcon /> : <LinkIcon />}
      {done ? 'Link copied' : 'Copy result link'}
    </button>
  )
}

export default function ResultPage({ id, mode }) {
  const [{ status, data, error }, retry] = useResult(id)
  const [selectedId, setSelectedId] = useState(null)
  const [scrollKey, setScrollKey] = useState(0)

  const candidates = useMemo(
    () => [...(data?.candidates || [])].sort((a, b) => (b.similarity ?? 0) - (a.similarity ?? 0)),
    [data],
  )

  const select = (next, source) => {
    setSelectedId(next)
    if (source === 'graph') setScrollKey((k) => k + 1)
  }

  if (status === 'loading') {
    return (
      <main className="page">
        <p className="muted state-note" aria-live="polite">
          <span className="spinner spinner--sm" aria-hidden="true" /> Loading result…
        </p>
      </main>
    )
  }

  if (status === 'error') {
    const missing = error.kind === 'not_found'
    return (
      <main className="page">
        <StatusBanner
          variant="error"
          action={
            missing ? null : (
              <button type="button" className="btn btn--ghost btn--sm" onClick={retry}>
                Retry
              </button>
            )
          }
        >
          {error.message}
        </StatusBanner>
        <Link to="/" className="btn btn--primary state-cta">
          Start a new reconstruction
        </Link>
      </main>
    )
  }

  const fields = data.structured_fields
  const confidence = data.confidence
  const degraded = data.status !== 'completed' || !fields
  const failed = data.status === 'failed'
  const top = candidates[0]
  const hasGraph = data.graph && data.graph.nodes?.length > 1
  const label = modeLabel(mode)

  return (
    <main className="page">
      <header className="result-head">
        <div>
          <span className="label eyebrow">PRISM / ANALYSIS REPORT</span>
          <h1 className="result-head__title">{failed ? 'Analysis failed.' : degraded ? 'Your image, partly decoded.' : 'Your image, decoded.'}</h1>
          <dl className="meta">
            <div className="meta__item meta__item--id">
              <dt className="label">ID</dt>
              <dd className="mono-sm" title={data.id}>
                {data.id}
              </dd>
            </div>
            {label && (
              <div className="meta__item">
                <dt className="label">MODE</dt>
                <dd className="mono-sm">{label.replace(' MODE', '')}</dd>
              </div>
            )}
            {Number.isFinite(data.timings?.total_ms) && (
              <div className="meta__item">
                <dt className="label">TOTAL TIME</dt>
                <dd className="mono-sm">{formatMs(data.timings.total_ms)}</dd>
              </div>
            )}
            <div className="meta__item">
              <dt className="label">STATUS</dt>
              <dd className="mono-sm status">
                <span className={`dot ${degraded ? 'is-warn' : 'is-on'}`} />
                {degraded ? 'DEGRADED' : 'COMPLETED'}
              </dd>
            </div>
          </dl>
        </div>
        <div className="result-head__actions">
          <CopyLink />
          <Link to="/" className="btn btn--primary">
            <PlusIcon /> New reconstruction
          </Link>
        </div>
      </header>

      {degraded && (
        <StatusBanner variant="warning">
          {failed && data.error
            ? data.error
            : 'Partial result: model analysis unavailable, showing nearest matches.'}
        </StatusBanner>
      )}

      <div className="results">
        <div className="results__left">
          <ImagePreview src={imageUrl(data.id)} filename={data.input?.filename} />
        </div>
        <div className="results__right">
          {!degraded && <PromptCard fields={fields} />}
          {!degraded && confidence && <ConfidenceMeter confidence={confidence} />}
          {degraded && top && (
            <section className="card rise-in">
              <h2 className="label">CLOSEST RETRIEVED PROMPT</h2>
              <p className="muted degraded-note">
                Nearest matches are available, but full model analysis could not be completed for this image.
              </p>
              <p className="prompt-card__subject">{top.prompt}</p>
              <span className="mono-sm">SIMILARITY {pct(top.similarity)}</span>
            </section>
          )}
          <TimingDetails timings={data.timings} />
        </div>
      </div>

      {candidates.length > 0 && (
        <section className="explore" aria-labelledby="explore-heading">
          <div className="explore__panel">
            <header className="section-head">
              <div>
                <span className="label">02 / CANDIDATES</span>
                <h2 id="explore-heading">Similar prompts</h2>
                <p className="muted">Explore the closest prompt matches retrieved from the DiffusionDB dataset.</p>
              </div>
              <span className="mono-sm count">{candidates.length} MATCHES</span>
            </header>
            <CandidateList candidates={candidates} selectedId={selectedId} scrollKey={scrollKey} onSelect={select} />
          </div>

          {hasGraph && (
            <div className="explore__panel">
              <header className="section-head">
                <div>
                  <span className="label">03 / SIMILARITY MAP</span>
                  <h2>Prompt similarity map</h2>
                  <p className="muted">Explore relationships between the retrieved prompt candidates.</p>
                </div>
              </header>
              <SimilarityGraph graph={data.graph} selectedId={selectedId} onSelect={select} />
            </div>
          )}
        </section>
      )}
    </main>
  )
}
