import { SIZE, type Commons } from './commons';

const TONES = ['var(--s1)', 'var(--s2)', 'var(--s3)', 'var(--s4)', 'var(--s5)', 'var(--s6)'];
export function Grid({ env, label }: { env: Commons; label: string }) {
  const u = 10;
  return (
    <svg viewBox={`-1 -1 ${SIZE * u + 2} ${SIZE * u + 2}`} className="block w-full max-w-[34rem]" role="img" aria-label={label}>
      <rect width={SIZE * u} height={SIZE * u} fill="var(--raised)" rx="1.5" />
      {Array.from({ length: SIZE - 1 }, (_, i) => <path key={i} d={`M${(i + 1) * u} 0V${SIZE * u}M0 ${(i + 1) * u}H${SIZE * u}`} stroke="var(--line)" strokeWidth="0.25" />)}
      {env.items.map(([x, y]) => <rect key={`${x},${y}`} x={x * u + 3.2} y={y * u + 3.2} width="3.6" height="3.6" rx="0.8" fill="var(--ink)" transform={`rotate(45 ${x * u + 5} ${y * u + 5})`} />)}
      {env.pos.map(([x, y], i) => (
        <g key={i} style={{ transform: `translate(${x * u + 5}px, ${y * u + 5}px)`, transition: 'transform 110ms linear' }}>
          {env.blocked[i] && <circle r="4.7" fill="none" stroke="var(--bad)" strokeWidth="0.7" />}
          <circle r="3.7" fill={TONES[i]} /><text y="1.5" textAnchor="middle" fontSize="4.2" fontWeight="600" fill="#fff">{i + 1}</text>
        </g>))}
    </svg>
  );
}
