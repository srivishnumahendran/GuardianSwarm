import { int } from '../lib/format';
import type { Network } from '../lib/types';

const ROLE: [RegExp, string][] = [
  [/target/i, 'Target critic'], [/critic|q1|q2/i, 'Critic'], [/log_std/, 'Actor spread'], [/mean|actor/i, 'Actor'],
];
const role = (n: string) => ROLE.find(([r]) => r.test(n))?.[1] ?? n;
/** Drawn from the tensor shapes stored in the checkpoint. */
export function NetworkDiagram({ networks }: { networks: Network[] }) {
  return (
    <div className="space-y-4">{networks.map((n) => (
      <div key={n.name + n.layers.join()}>
        <div className="mb-1.5 text-sm"><b className="font-medium">{role(n.name)}</b> <span className="text-muted">{n.copies > 1 ? `${n.copies} separate networks` : 'one network'}{n.layers[0] === 258 || n.layers[0] === 270 ? ', sees all three agents (training only)' : ''}</span></div>
        <div className="flex items-center gap-1 overflow-x-auto pb-1" tabIndex={0} role="img" aria-label={`Layers: ${n.layers.join(' to ')}`}>
          {n.layers.map((w, i) => (
            <div key={i} className="flex items-center gap-1">
              {i > 0 && <span className="w-8 border-t border-line text-center text-[10px] text-muted">{i < n.layers.length - 1 ? 'tanh' : ''}</span>}
              <div className="flex w-14 items-center justify-center rounded border border-line bg-raised font-mono text-xs" style={{ height: 24 + Math.sqrt(w) * 3 }}>{int(w)}</div>
            </div>))}
        </div>
      </div>))}
    </div>
  );
}
