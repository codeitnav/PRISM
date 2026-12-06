const BASE = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:4000').replace(/\/$/, '')

export const imageUrl = (id) => `${BASE}/api/reconstruct/${id}/image`

export const MESSAGES = {
  validation: 'Please upload a valid PNG or JPG image under 20 MB.',
  unavailable: 'PRISM could not connect to the analysis service. Please try again.',
  network: 'Something went wrong while connecting to PRISM.',
  not_found: 'This result could not be found. It may have been removed or the link is incorrect.',
}

export class ApiError extends Error {
  constructor(kind, status = null) {
    super(MESSAGES[kind] || MESSAGES.network)
    this.kind = kind
    this.status = status
  }
}

function kindFor(status) {
  if (status === 400 || status === 413 || status === 422) return 'validation'
  if (status === 404) return 'not_found'
  if (status === 502 || status === 503 || status === 504) return 'unavailable'
  return 'network'
}

async function request(path, init) {
  let res
  try {
    res = await fetch(`${BASE}${path}`, init)
  } catch (err) {
    if (err.name === 'AbortError') throw err
    throw new ApiError('network')
  }
  if (!res.ok) throw new ApiError(kindFor(res.status), res.status)
  try {
    return await res.json()
  } catch {
    throw new ApiError('network')
  }
}

export function reconstruct(file, signal) {
  const form = new FormData()
  form.append('modality', 'image')
  form.append('image', file, file.name)
  return request('/api/reconstruct', { method: 'POST', body: form, signal })
}

export const getReconstruction = (id, signal) =>
  request(`/api/reconstruct/${encodeURIComponent(id)}`, { signal })

export const getStatus = (signal) => request('/api/status', { signal })
