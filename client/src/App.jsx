import Navbar from './components/Navbar.jsx'
import { useMode } from './lib/useMode.js'
import ResultPage from './pages/ResultPage.jsx'
import UploadPage from './pages/UploadPage.jsx'
import Link from './components/Link.jsx'
import { usePath } from './router.js'

export default function App() {
  const path = usePath()
  const { mode, online } = useMode()
  const match = path.match(/^\/result\/([^/]+)\/?$/)

  let page
  if (match) page = <ResultPage key={match[1]} id={decodeURIComponent(match[1])} mode={mode} />
  else if (path === '/') page = <UploadPage mode={mode} />
  else
    page = (
      <main className="page page--narrow">
        <h1>Page not found</h1>
        <Link to="/" className="btn btn--primary state-cta">
          Back to upload
        </Link>
      </main>
    )

  return (
    <>
      <Navbar mode={mode} online={online} />
      {page}
    </>
  )
}
