export function BrandMark({ size = 28, className = '' }: { size?: number; className?: string }) {
  return (
    <svg
      className={`ps-mark ${className}`}
      width={size}
      height={size}
      viewBox="-24 -24 48 48"
      fill="none"
      aria-hidden="true"
    >
      <ellipse
        className="ps-mark-ring ps-mark-a"
        cx="0"
        cy="0"
        rx="17"
        ry="11"
        transform="rotate(-24)"
        stroke="currentColor"
        strokeWidth="1.45"
        strokeOpacity="0.92"
      />
      <ellipse
        className="ps-mark-ring ps-mark-b"
        cx="0"
        cy="0"
        rx="17"
        ry="11"
        transform="rotate(36)"
        stroke="var(--ps-mark-accent, #C9AE80)"
        strokeWidth="1.35"
        strokeOpacity="0.88"
      />
      <ellipse
        className="ps-mark-ring ps-mark-c"
        cx="0"
        cy="0"
        rx="11"
        ry="17"
        transform="rotate(6)"
        stroke="currentColor"
        strokeWidth="1.25"
        strokeOpacity="0.58"
      />
      <circle className="ps-mark-core" cx="0" cy="0" r="3.4" fill="currentColor" />
    </svg>
  );
}
