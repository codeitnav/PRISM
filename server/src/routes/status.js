import { Router } from 'express'

import { env } from '../config/env.js'

const router = Router()

router.get('/api/status', async (_req, res) => {
  try {
    const mlRes = await fetch(`${env.mlServiceUrl}/health`, { signal: AbortSignal.timeout(3000) })
    const body = await mlRes.json()
    return res.status(200).json({ ml: 'up', decomposer_mode: body.decomposer_mode ?? null })
  } catch {
    return res.status(200).json({ ml: 'down', decomposer_mode: null })
  }
})

export default router
