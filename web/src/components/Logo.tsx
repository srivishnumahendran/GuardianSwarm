const KITE = 'M16 3.6 20.6 12 16 10 11.4 12Z';
/** Three agents, one shared point: the mark is drawn from the same kite rotated in thirds. */
export function Logo({ size = 28 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="2 2 28 28" aria-hidden fill="currentColor">
      {[0, 120, 240].map((a) => <path key={a} d={KITE} transform={`rotate(${a} 16 16.6)`} />)}
      <circle cx="16" cy="16.6" r="2.3" fill="var(--accent)" />
    </svg>
  );
}
