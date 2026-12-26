import { pct } from '../lib/format';

// Outcomes sum to one, so they are always shown together.
export const OUTCOMES = [
  ['interception_rate', 'Intercepted', 'var(--s1)'], ['breach_rate', 'Breached', 'var(--bad)'],
  ['unresolved_rate', 'Unresolved', 'var(--neutral)'], ['intruder_failure_rate', 'Intruder crashed', 'var(--s4)'],
] as const;
export function OutcomeLegend() {
  return <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">{OUTCOMES.map(([k, n, c]) => <li key={k} className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: c }} />{n}</li>)}</ul>;
}
export function OutcomeBar({ values, legend }: { values: number[]; legend?: boolean }) {
  const text = OUTCOMES.map(([, n], i) => `${n} ${pct(values[i])}`).join(', ');
  return (
    <div>
      <div className="flex h-5 gap-0.5" role="img" aria-label={text} title={text}>
        {values.map((v, i) => v > 0.001 && <div key={i} className="rounded-xs" style={{ width: `${v * 100}%`, background: OUTCOMES[i][2] }} />)}
      </div>
      {legend && <ul className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs">{OUTCOMES.map(([k, n, c], i) => <li key={k} className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: c }} /><b className="font-medium">{pct(values[i])}</b><span className="text-muted">{n}</span></li>)}</ul>}
    </div>
  );
}
