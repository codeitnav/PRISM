import { useEffect, useState } from 'react'

import { formatBytes } from '../lib/format.js'
import { CloseIcon, ExpandIcon } from './Icons.jsx'

export default function ImagePreview({ src, filename }) {
  const [dims, setDims] = useState(null)
  const [size, setSize] = useState(null)
  const [failed, setFailed] = useState(false)
  const [open, setOpen] = useState(false)

  useEffect(() => {
    const ctrl = new AbortController()
    fetch(src, { method: 'HEAD', signal: ctrl.signal })
      .then((r) => {
        const len = Number(r.headers.get('content-length'))
        if (r.ok && len) setSize(len)
      })
      .catch(() => {})
    return () => ctrl.abort()
  }, [src])

  useEffect(() => {
    if (!open) return undefined
    const onKey = (e) => e.key === 'Escape' && setOpen(false)
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [open])

  const meta = [dims && `${dims.w} × ${dims.h}`, formatBytes(size)].filter(Boolean).join(' · ')

  return (
    <figure className="preview">
      <span className="label">INPUT IMAGE</span>
      <div className="preview__frame">
        {failed ? (
          <p className="muted preview__missing">Image file is no longer available.</p>
        ) : (
          <>
            <img
              src={src}
              alt={filename || 'Uploaded image'}
              onLoad={(e) => setDims({ w: e.target.naturalWidth, h: e.target.naturalHeight })}
              onError={() => setFailed(true)}
              onClick={() => setOpen(true)}
            />
            <button type="button" className="icon-btn preview__expand" onClick={() => setOpen(true)} aria-label="Expand image">
              <ExpandIcon />
            </button>
          </>
        )}
      </div>
      <figcaption className="preview__caption">
        <span className="preview__name" title={filename || ''}>
          {filename || 'Untitled image'}
        </span>
        {meta && <span className="mono-sm">{meta}</span>}
      </figcaption>
      {open && (
        <div className="lightbox fade-in" role="dialog" aria-modal="true" aria-label="Image preview" onClick={() => setOpen(false)}>
          <button type="button" className="icon-btn lightbox__close" onClick={() => setOpen(false)} aria-label="Close">
            <CloseIcon />
          </button>
          <img src={src} alt={filename || 'Uploaded image'} onClick={(e) => e.stopPropagation()} />
        </div>
      )}
    </figure>
  )
}
