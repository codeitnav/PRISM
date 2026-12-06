import { useEffect, useMemo, useRef, useState } from 'react'

import { GRAPH_H, GRAPH_W, layoutGraph } from '../lib/graphLayout.js'
import { pct } from '../lib/format.js'
import { MinusIcon, PlusIcon, ResetIcon } from './Icons.jsx'

const MIN_K = 0.5
const MAX_K = 4
const HOME = { k: 1, x: 0, y: 0 }

export default function SimilarityGraph({ graph, selectedId, onSelect }) {
  const layout = useMemo(() => layoutGraph(graph), [graph])
  const svgRef = useRef(null)
  const wrapRef = useRef(null)
  const drag = useRef(null)
  const [view, setView] = useState(HOME)
  const [hover, setHover] = useState(null)

  const linked = useMemo(() => {
    if (!selectedId) return null
    const set = new Set([selectedId])
    for (const e of layout.edges) {
      if (e.source === selectedId) set.add(e.target)
      if (e.target === selectedId) set.add(e.source)
    }
    return set
  }, [layout, selectedId])

  const toSvg = (clientX, clientY) => {
    const svg = svgRef.current
    const pt = svg.createSVGPoint()
    pt.x = clientX
    pt.y = clientY
    return pt.matrixTransform(svg.getScreenCTM().inverse())
  }

  const zoomAt = (factor, px = GRAPH_W / 2, py = GRAPH_H / 2) =>
    setView((v) => {
      const k = Math.min(MAX_K, Math.max(MIN_K, v.k * factor))
      const r = k / v.k
      return { k, x: px - (px - v.x) * r, y: py - (py - v.y) * r }
    })

  useEffect(() => {
    const svg = svgRef.current
    const onWheel = (e) => {
      e.preventDefault()
      const p = toSvg(e.clientX, e.clientY)
      zoomAt(e.deltaY < 0 ? 1.12 : 1 / 1.12, p.x, p.y)
    }
    svg.addEventListener('wheel', onWheel, { passive: false })
    return () => svg.removeEventListener('wheel', onWheel)
  }, [])

  const onPointerDown = (e) => {
    if (e.target.closest('.gnode')) return
    drag.current = { x: e.clientX, y: e.clientY, moved: false }
    e.currentTarget.setPointerCapture(e.pointerId)
  }

  const onPointerMove = (e) => {
    const d = drag.current
    if (!d) return
    const dx = e.clientX - d.x
    const dy = e.clientY - d.y
    if (!d.moved && Math.hypot(dx, dy) < 3) return
    d.moved = true
    const rect = svgRef.current.getBoundingClientRect()
    const s = Math.max(GRAPH_W / rect.width, GRAPH_H / rect.height)
    d.x = e.clientX
    d.y = e.clientY
    setView((v) => ({ ...v, x: v.x + dx * s, y: v.y + dy * s }))
  }

  const onPointerUp = () => {
    const d = drag.current
    drag.current = null
    if (d && !d.moved) onSelect(null)
  }

  const showTip = (e, node) => {
    const rect = wrapRef.current.getBoundingClientRect()
    setHover({ node, x: e.clientX - rect.left, y: e.clientY - rect.top })
  }

  const dim = (id) => (linked && !linked.has(id) ? ' is-dim' : '')
  const w = hover ? layout.toInput.get(hover.node.id) : null

  return (
    <div className="graph" ref={wrapRef}>
      <svg
        ref={svgRef}
        className="graph__svg"
        viewBox={`0 0 ${GRAPH_W} ${GRAPH_H}`}
        role="group"
        aria-label="Prompt similarity map"
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={() => (drag.current = null)}
      >
        <g transform={`translate(${view.x} ${view.y}) scale(${view.k})`}>
          {layout.edges.map((e, i) => {
            const a = layout.byId.get(e.source)
            const b = layout.byId.get(e.target)
            if (!a || !b) return null
            const on = selectedId && (e.source === selectedId || e.target === selectedId)
            const faded = selectedId && !on
            return (
              <line
                key={`${e.source}-${e.target}-${i}`}
                className={`gedge${on ? ' is-on' : ''}${faded ? ' is-dim' : ''}`}
                x1={a.x}
                y1={a.y}
                x2={b.x}
                y2={b.y}
                strokeOpacity={on ? 0.9 : 0.14 + e.weight * 0.3}
                strokeWidth={(on ? 1.6 : 0.8 + e.weight * 0.6) / Math.sqrt(view.k)}
              />
            )
          })}
          {layout.nodes.map((n) => {
            const isInput = n.type === 'input'
            const active = n.id === selectedId
            const r = (isInput ? 10 : active ? 8.5 : 6) / Math.sqrt(view.k)
            return (
              <g
                key={n.id}
                className={`gnode${isInput ? ' is-input' : ''}${active ? ' is-active' : ''}${dim(n.id)}`}
                transform={`translate(${n.x} ${n.y})`}
                tabIndex={isInput ? -1 : 0}
                role={isInput ? undefined : 'button'}
                aria-label={isInput ? 'Input image' : n.prompt || n.label}
                aria-pressed={isInput ? undefined : active}
                onClick={() => !isInput && onSelect(active ? null : n.id, 'graph')}
                onKeyDown={(e) => !isInput && (e.key === 'Enter' || e.key === ' ') && (e.preventDefault(), onSelect(active ? null : n.id, 'graph'))}
                onPointerEnter={(e) => showTip(e, n)}
                onPointerMove={(e) => showTip(e, n)}
                onPointerLeave={() => setHover(null)}
              >
                {(isInput || active) && <circle r={r + 5 / Math.sqrt(view.k)} className="gnode__ring" />}
                <circle r={r} className="gnode__dot" />
                {isInput && (
                  <text y={-(r + 10 / Math.sqrt(view.k))} className="gnode__label" fontSize={11 / Math.sqrt(view.k)}>
                    INPUT
                  </text>
                )}
              </g>
            )
          })}
        </g>
      </svg>

      <div className="graph__controls">
        <button type="button" className="icon-btn icon-btn--dark" onClick={() => zoomAt(1.25)} aria-label="Zoom in">
          <PlusIcon />
        </button>
        <button type="button" className="icon-btn icon-btn--dark" onClick={() => zoomAt(1 / 1.25)} aria-label="Zoom out">
          <MinusIcon />
        </button>
        <button type="button" className="icon-btn icon-btn--dark" onClick={() => setView(HOME)} aria-label="Reset view">
          <ResetIcon />
        </button>
      </div>

      <div className="graph__legend">
        <span>
          <i className="swatch swatch--input" />
          <span className="label">INPUT</span>
        </span>
        <span>
          <i className="swatch" />
          <span className="label">CANDIDATE</span>
        </span>
        <span className="label">DISTANCE FROM INPUT = 1 − SIMILARITY</span>
      </div>

      {hover && (
        <div className="graph__tip" style={{ left: hover.x, top: hover.y }} role="tooltip">
          <span className="label">{hover.node.type === 'input' ? 'INPUT IMAGE' : `CANDIDATE · ${hover.node.id}`}</span>
          {hover.node.type !== 'input' && <p>{hover.node.prompt || hover.node.label}</p>}
          {w != null && <span className="mono-sm">SIMILARITY {pct(w)}</span>}
          {hover.node.style_cluster && <span className="mono-sm">CLUSTER {hover.node.style_cluster}</span>}
        </div>
      )}
    </div>
  )
}
