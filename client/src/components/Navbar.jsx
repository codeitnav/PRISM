import { modeLabel } from '../lib/format.js'
import Link from './Link.jsx'
import Logo from './Logo.jsx'

const REPO = 'https://github.com/codeitnav/PRISM'

export default function Navbar({ mode, online }) {
  const label = modeLabel(mode)
  const dot = online === false ? 'is-off' : online ? 'is-on' : ''
  return (
    <header className="navbar">
      <div className="navbar__inner">
        <Link to="/" className="brand" aria-label="PRISM home">
          <Logo />
          <span className="brand__text">
            <span className="brand__name">PRISM</span>
            <span className="label brand__sub">PROMPT RECONSTRUCTION LAB</span>
          </span>
        </Link>
        <nav className="navbar__links" aria-label="Primary">
          <Link to="/" className="navbar__link">
            Reconstruct
          </Link>
          <a className="navbar__link navbar__link--secondary" href={REPO} target="_blank" rel="noreferrer">
            About PRISM
          </a>
          <a
            className="navbar__link navbar__link--secondary"
            href={`${REPO}/tree/main/docs`}
            target="_blank"
            rel="noreferrer"
          >
            Documentation
          </a>
        </nav>
        <div className="mode" title={online === false ? 'Analysis service unreachable' : 'Decomposition mode'}>
          <span className={`dot ${dot}`} />
          <span className="label">{online === false ? 'OFFLINE' : label || '···'}</span>
        </div>
      </div>
    </header>
  )
}
