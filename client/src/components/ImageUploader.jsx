import { useRef, useState } from 'react'

import { formatBytes, isValidImage } from '../lib/format.js'
import { MESSAGES } from '../api.js'
import { UploadIcon } from './Icons.jsx'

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
      <input
        ref={inputRef}
        type="file"
        accept="image/png,image/jpeg"
        hidden
        onChange={onPick}
        aria-label="Choose an image"
      />
      {file ? (
        <div className="uploader uploader--filled fade-in">
          <img className="uploader__thumb" src={previewUrl} alt="Selected upload preview" />
          <div className="uploader__meta">
            <span className="label">SELECTED IMAGE</span>
            <p className="uploader__name" title={file.name}>
              {file.name}
            </p>
            <p className="mono-sm">{formatBytes(file.size)}</p>
            <div className="uploader__actions">
              <button type="button" className="btn btn--ghost" onClick={open} disabled={disabled}>
                Replace
              </button>
              <button type="button" className="btn btn--ghost" onClick={clear} disabled={disabled}>
                Remove
              </button>
            </div>
          </div>
        </div>
      ) : (
        <div
          className={`uploader dropzone ${dragging ? 'is-dragging' : ''} ${invalid ? 'is-invalid' : ''}`}
          role="button"
          tabIndex={0}
          onClick={open}
          onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && (e.preventDefault(), open())}
          onDragOver={(e) => {
            e.preventDefault()
            setDragging(true)
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
        >
          <UploadIcon className="dropzone__icon" width={28} height={28} />
          <p className="dropzone__title">Drop your image here</p>
          <p className="dropzone__sub">
            or <span className="dropzone__browse">browse files</span>
          </p>
          <p className="mono-sm">PNG, JPG supported · Maximum 20 MB</p>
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
