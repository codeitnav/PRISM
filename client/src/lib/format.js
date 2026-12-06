export const MAX_BYTES = 20 * 1024 * 1024
export const ACCEPTED_TYPES = ['image/png', 'image/jpeg']

export function isValidImage(file) {
  return !!file && ACCEPTED_TYPES.includes(file.type) && file.size > 0 && file.size <= MAX_BYTES
}

export function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) return null
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

export const pct = (v, digits = 1) => (Number.isFinite(v) ? `${(v * 100).toFixed(digits)}%` : 'N/A')

export function formatMs(ms) {
  if (!Number.isFinite(ms)) return null
  return ms >= 10000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`
}

export function formatClock(seconds) {
  const m = String(Math.floor(seconds / 60)).padStart(2, '0')
  const s = String(seconds % 60).padStart(2, '0')
  return `${m}:${s}`
}

export function buildPrompt(fields) {
  if (!fields) return ''
  const parts = [fields.subject, fields.style, fields.medium, fields.lighting, fields.tone, ...(fields.modifiers || [])]
  const main = parts.filter((p) => typeof p === 'string' && p.trim()).join(', ')
  const negatives = (fields.negative_constraints || []).filter(Boolean)
  return negatives.length ? `${main}\nNegative prompt: ${negatives.join(', ')}` : main
}

export function modeLabel(mode) {
  if (mode === 'fast') return 'FAST MODE'
  if (mode === 'lora') return 'LoRA MODE'
  return null
}
