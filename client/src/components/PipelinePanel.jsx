import { INDEX_SIZE } from '../lib/sample.js'
import { ImageIcon, LayersIcon, SearchIcon, VectorIcon } from './Icons.jsx'

const STAGES = [
  { Icon: ImageIcon, title: 'YOUR IMAGE', text: 'You upload an AI-generated image.' },
  { Icon: VectorIcon, title: 'VISUAL ANALYSIS', text: 'Key visual features are read from your image.' },
  { Icon: SearchIcon, title: 'MATCHING', text: 'Similar prompts are found in a reference collection.' },
  { Icon: LayersIcon, title: 'RECONSTRUCTION', text: 'A structured prompt is written for you.' },
]

export default function PipelinePanel() {
  return (
    <aside className="pipeline" aria-labelledby="pipeline-heading">
      <header>
        <span className="label pipeline__kicker">ANALYSIS PIPELINE</span>
        <h2 id="pipeline-heading">Inside the pipeline</h2>
        <p>How PRISM understands your image.</p>
      </header>
      <ol className="stages-tl">
        {STAGES.map(({ Icon, title, text }, i) => (
          <li key={title} className={`stage ${i === STAGES.length - 1 ? 'is-final' : ''}`}>
            <span className="stage__node">
              <Icon width={18} height={18} />
            </span>
            <div className="stage__body">
              <span className="stage__title">
                <span className="mono-sm">0{i + 1}</span> {title}
              </span>
              <p>{text}</p>
            </div>
          </li>
        ))}
      </ol>
      <footer className="pipeline__foot">
        <span className="mono-sm">{INDEX_SIZE.toLocaleString('en-US')} REFERENCE PROMPTS</span>
      </footer>
    </aside>
  )
}
