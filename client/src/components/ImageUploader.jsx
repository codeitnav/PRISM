import { useRef, useState } from 'react'

import { MESSAGES } from '../api.js'
import { formatBytes, isValidImage } from '../lib/format.js'
import { FrameIcon } from './Icons.jsx'

const Marks = () => (
  <span className="marks" aria-hidden="true">
    <i /> <i /> <i /> <i />
  </span>
)

export default function ImageUploader({ file, previewUrl, disabled, onSelect, onClear }) {
  const inputRef = useRef(null)
  const [dragging, setDragging] = useState(false)
  const [invalid, setInvalid] = useState(false)

  const accept = (f) => {
    if (!f) return
    if (!isValidImage(f)) {
      setInvalid(true)
      return
    }
    setInvalid(false)
    onSelect(f)
  }

  const open = () => !disabled && inputRef.current?.click()

  const onDrop = (e) => {
    e.preventDefault()
    setDragging(false)
    if (!disabled) accept(e.dataTransfer.files?.[0])
  }

  const clear = () => {
    setInvalid(false)
    if (inputRef.current) inputRef.current.value = ''
    onClear()
  }

  const onPick = (e) => {
    accept(e.target.files?.[0])
    e.target.value = ''
  }

  return (
    <div>
      <input ref={inputRef} type="file" accept="image/png,image/jpeg" hidden onChange={onPick} aria-label="Choose an image" />
      {file ? (
        <div className="canvas canvas--filled fade-in">
          <span className="label canvas__label">IMAGE INPUT / 01</span>
          <div className="canvas__stage">
            <img src={previewUrl} alt="Selected upload preview" />
          </div>
          <div className="canvas__bar">
            <div className="canvas__file">
              <span className="canvas__name" title={file.name}>
                {file.name}
              </span>
              <span className="mono-sm">{formatBytes(file.size)}</span>
            </div>
            <div className="canvas__actions">
              <button type="button" className="btn btn--dark-ghost btn--sm" onClick={open} disabled={disabled}>
                Replace
              </button>
              <button type="button" className="btn btn--dark-ghost btn--sm" onClick={clear} disabled={disabled}>
                Remove
              </button>
            </div>
          </div>
        </div>
      ) : (
        <div
          className={`canvas canvas--empty ${dragging ? 'is-dragging' : ''} ${invalid ? 'is-invalid' : ''}`}
          role="button"
          tabIndex={0}
          aria-label="Upload an image. Drop a file or press Enter to browse."
          onClick={open}
          onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && (e.preventDefault(), open())}
          onDragOver={(e) => {
            e.preventDefault()
            setDragging(true)
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
        >
          <Marks />
          <span className="label canvas__label">IMAGE INPUT / 01</span>
          <div className="canvas__center">
            <span className="canvas__icon">
              <FrameIcon width={34} height={34} strokeWidth={1.25} />
            </span>
            <h2 className="canvas__title">{dragging ? 'Release to load it.' : 'Bring your image into focus.'}</h2>
            <p className="canvas__sub">Drop an AI-generated image here or browse your files.</p>
            <button
              type="button"
              className="btn btn--ghost"
              onClick={(e) => {
                e.stopPropagation()
                open()
              }}
            >
              Browse files
            </button>
          </div>
          <span className="mono-sm canvas__formats">PNG / JPG · MAXIMUM 20 MB</span>
        </div>
      )}
      {invalid && (
        <p className="field-error" role="alert">
          {MESSAGES.validation}
        </p>
      )}
    </div>
  )
}
