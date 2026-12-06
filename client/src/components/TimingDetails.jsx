import { formatMs } from '../lib/format.js'
import Collapse from './Collapse.jsx'

const ROWS = [
  ['retrieval_ms', 'RETRIEVAL TIME'],
  ['captioning_ms', 'CAPTIONING TIME'],
  ['decomposition_ms', 'DECOMPOSITION TIME'],
  ['total_ms', 'TOTAL TIME'],
]

export default function TimingDetails({ timings }) {
  if (!timings) return null
  const rows = ROWS.filter(([key]) => Number.isFinite(timings[key]))
  if (!rows.length) return null
  return (
    <Collapse title="Technical details">
      <dl className="timings">
        {rows.map(([key, label]) => (
          <div key={key} className="timings__row">
            <dt className="label">{label}</dt>
            <dd className="mono-sm">{formatMs(timings[key])}</dd>
          </div>
        ))}
      </dl>
    </Collapse>
  )
}
