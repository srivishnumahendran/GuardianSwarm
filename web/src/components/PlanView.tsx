import { agentCode, agentColor, aliveAt, locate, position } from '../lib/replay';
import type { Environment, Replay } from '../lib/types';

/** Top-down SVG replay, used when WebGL is unavailable. */
export function PlanView({ replay, env, t, selected }: { replay: Replay; env: Environment; t: number; selected: number | null }) {
  const [f, k] = locate(replay, t);
  return (
    <svg viewBox="-84 -84 168 168" className="h-full w-full" role="img" aria-label="Top-down replay of the recorded episode">
      <rect x="-80" y="-80" width="160" height="160" fill="var(--raised)" />
      {[...env.buildings, ...env.assets].map((b) => <rect key={b.name} x={b.xy[0] - b.size[0] / 2} y={-b.xy[1] - b.size[1] / 2} width={b.size[0]} height={b.size[1]} fill={b.poi ? 'var(--s4)' : 'var(--neutral)'} opacity="0.6"><title>{b.name.replaceAll('_', ' ')}</title></rect>)}
      {[0, 1, 2, 3, 4, 5].map((i) => {
        const path = replay.track.pos.slice(Math.max(0, f - 120), f + 1).map((p) => `${p[i * 3] / 100},${-p[i * 3 + 1] / 100}`).join(' ');
        const [x, y] = position(replay, i, f, k);
        return <g key={i} stroke={agentColor(i)}><polyline points={path} fill="none" strokeWidth="0.6" />{aliveAt(replay, f, i) && <><circle cx={x} cy={-y} r={selected === i ? 2.6 : 1.8} fill={agentColor(i)} /><text x={x + 3} y={-y} fontSize="4" fill="var(--ink)" stroke="none">{agentCode(i)}</text></>}</g>;
      })}
    </svg>
  );
}
