const STEPS = [
  { key: 'IMAGE', note: 'Your upload' },
  { key: 'EMBEDDING', note: 'CLIP vector' },
  { key: 'RETRIEVAL', note: 'Nearest prompts' },
  { key: 'RECONSTRUCTION', note: 'Structured fields' },
]

export default function WorkflowDiagram() {
  return (
    <aside className="workflow" aria-label="How PRISM works">
      <span className="label">PIPELINE</span>
      <ol className="workflow__list">
        {STEPS.map((s, i) => (
          <li key={s.key} className="workflow__step">
            <span className="workflow__node" aria-hidden="true">
              <i />
            </span>
            <span className="workflow__text">
              <span className="workflow__key">{s.key}</span>
              <span className="workflow__note">{s.note}</span>
            </span>
            <span className="mono-sm workflow__idx">0{i + 1}</span>
          </li>
        ))}
      </ol>
    </aside>
  )
}
