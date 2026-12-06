import Link from './Link.jsx'
import Logo from './Logo.jsx'

export default function Navbar() {
  return (
    <header className="navbar">
      <div className="navbar__inner">
        <Link to="/" className="brand" aria-label="PRISM home">
          <Logo />
          <span className="brand__text">
            <span className="brand__name">PRISM</span>
            <span className="label brand__sub">VISUAL INTELLIGENCE LAB</span>
          </span>
        </Link>
        <nav className="navbar__links" aria-label="Primary">
          <Link to="/" className="navbar__link">
            Reconstruct
          </Link>
        </nav>
      </div>
    </header>
  )
}
