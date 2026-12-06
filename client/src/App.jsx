import Navbar from './components/Navbar.jsx'
import ResultPage from './pages/ResultPage.jsx'
import UploadPage from './pages/UploadPage.jsx'
import Link from './components/Link.jsx'
import { usePath } from './router.js'

export default function App() {
  const path = usePath()
  const match = path.match(/^\/result\/([^/]+)\/?$/)

  let page
  if (match) page = <ResultPage key={match[1]} id={decodeURIComponent(match[1])} />
  else if (path === '/') page = <UploadPage />
  else
    page = (
      <main className="page">
        <h1>Page not found</h1>
        <Link to="/" className="btn btn--primary state-cta">
          Back to upload
        </Link>
      </main>
    )

  return (
    <>
      <Navbar />
      {page}
    </>
  )
}
