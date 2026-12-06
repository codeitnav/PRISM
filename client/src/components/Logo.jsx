export default function Logo({ size = 28 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" fill="none" aria-hidden="true">
      <rect x="3" y="9" width="17" height="17" rx="3" stroke="#20201F" strokeWidth="1.5" />
      <rect x="9" y="5" width="17" height="17" rx="3" fill="#EEEAFE" stroke="#7565D8" strokeWidth="1.5" />
      <path d="M9 22 17.5 5.5 26 22" stroke="#20201F" strokeWidth="1.5" strokeLinejoin="round" />
    </svg>
  )
}
