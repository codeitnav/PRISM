export const GRAPH_W = 800
export const GRAPH_H = 560

const CX = GRAPH_W / 2
const CY = GRAPH_H / 2
const MARGIN = 36
const ITERATIONS = 280
const GOLDEN = 2.399963

// Input fixed at centre; candidate radius encodes 1 - similarity to the input.
export function layoutGraph(graph) {
  const nodes = graph.nodes.map((n) => ({ ...n, x: CX, y: CY, ring: 0 }))
  const input = nodes.find((n) => n.type === 'input')
  const cands = nodes.filter((n) => n !== input)
  const toInput = new Map()
  const links = []

  for (const e of graph.edges) {
    if (input && (e.source === input.id || e.target === input.id)) {
      toInput.set(e.source === input.id ? e.target : e.source, e.weight)
    } else {
      links.push(e)
    }
  }

  const dist = cands.map((n) => 1 - (toInput.get(n.id) ?? 0.5))
  const lo = Math.min(...dist)
  const span = Math.max(...dist) - lo || 1
  cands.forEach((n, i) => {
    n.ring = 100 + ((dist[i] - lo) / span) * 160
    const a = i * GOLDEN
    n.x = CX + Math.cos(a) * n.ring
    n.y = CY + Math.sin(a) * n.ring
  })

  const byId = new Map(nodes.map((n) => [n.id, n]))
  const springs = links
    .map((e) => ({ a: byId.get(e.source), b: byId.get(e.target), len: 70 + (1 - e.weight) * 260 }))
    .filter((s) => s.a && s.b && s.a !== input && s.b !== input)

  for (let it = 0; it < ITERATIONS; it++) {
    const cool = 1 - it / ITERATIONS
    const step = 0.1 + 0.8 * cool
    const fx = new Map(cands.map((n) => [n, [0, 0]]))

    for (let i = 0; i < cands.length; i++) {
      for (let j = i + 1; j < cands.length; j++) {
        const a = cands[i]
        const b = cands[j]
        const dx = a.x - b.x
        const dy = a.y - b.y
        const d = Math.max(Math.hypot(dx, dy), 1)
        const f = 3200 / (d * d)
        fx.get(a)[0] += (dx / d) * f
        fx.get(a)[1] += (dy / d) * f
        fx.get(b)[0] -= (dx / d) * f
        fx.get(b)[1] -= (dy / d) * f
      }
    }

    for (const { a, b, len } of springs) {
      const dx = b.x - a.x
      const dy = b.y - a.y
      const d = Math.max(Math.hypot(dx, dy), 1)
      const f = (d - len) * 0.03
      fx.get(a)[0] += (dx / d) * f
      fx.get(a)[1] += (dy / d) * f
      fx.get(b)[0] -= (dx / d) * f
      fx.get(b)[1] -= (dy / d) * f
    }

    for (const n of cands) {
      const dx = n.x - CX
      const dy = n.y - CY
      const d = Math.max(Math.hypot(dx, dy), 1)
      const pull = (n.ring - d) * 0.08
      const f = fx.get(n)
      f[0] += (dx / d) * pull
      f[1] += (dy / d) * pull
      n.x = Math.min(GRAPH_W - MARGIN, Math.max(MARGIN, n.x + f[0] * step))
      n.y = Math.min(GRAPH_H - MARGIN, Math.max(MARGIN, n.y + f[1] * step))
    }
  }

  return { nodes, edges: graph.edges, byId, toInput }
}
