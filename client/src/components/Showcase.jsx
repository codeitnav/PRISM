import { buildPrompt } from '../lib/format.js'
import { SAMPLE } from '../lib/sample.js'
import { ArrowIcon } from './Icons.jsx'

export default function Showcase() {
  const f = SAMPLE.fields
  return (
    <section className="showcase" aria-label="Example reconstruction">
      <header className="showcase__head">
        <span className="label">EXAMPLE / IMAGE → PROMPT</span>
        <p className="muted">An example of the structured prompt PRISM produces.</p>
      </header>
      <div className="showcase__body">
        <figure className="showcase__image">
          <img src={SAMPLE.image} alt="Sample AI-generated anime illustration of a rural Japanese home" loading="lazy" />
          <figcaption className="mono-sm">EXAMPLE IMAGE</figcaption>
        </figure>
        <div className="showcase__link" aria-hidden="true">
          <i />
          <ArrowIcon />
        </div>
        <div className="showcase__prompt">
          <span className="label">PROMPT</span>
          <p className="showcase__subject">{buildPrompt(f)}</p>
          <dl className="fields fields--compact">
            <div className="fields__row">
              <dt className="label">SUBJECT</dt>
              <dd>{f.subject}</dd>
            </div>
            <div className="fields__row">
              <dt className="label">STYLE</dt>
              <dd>{f.style}</dd>
            </div>
            <div className="fields__row">
              <dt className="label">MEDIUM</dt>
              <dd>{f.medium}</dd>
            </div>
            <div className="fields__row">
              <dt className="label">MODIFIERS</dt>
              <dd>
                <ul className="tags">
                  {f.modifiers.map((m) => (
                    <li key={m} className="tag">
                      {m}
                    </li>
                  ))}
                </ul>
              </dd>
            </div>
          </dl>
        </div>
      </div>
    </section>
  )
}
