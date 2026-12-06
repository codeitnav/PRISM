import { AlertIcon, InfoIcon } from './Icons.jsx'

export default function StatusBanner({ variant = 'info', children, action }) {
  const Icon = variant === 'info' ? InfoIcon : AlertIcon
  return (
    <div className={`banner banner--${variant}`} role={variant === 'error' ? 'alert' : 'status'}>
      <Icon className="banner__icon" />
      <p className="banner__text">{children}</p>
      {action}
    </div>
  )
}
