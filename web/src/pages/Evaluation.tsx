import { Download } from 'lucide-react';
import { useState } from 'react';
import { Link } from 'react-router';
import { OutcomeBar, OutcomeLegend, OUTCOMES } from '../components/OutcomeBar';
import { Help, Load, PageHead, Section, Select, Tabs } from '../components/ui';
import { apiUrl, useApi } from '../lib/api';
import { ALGO_COLOR, ALGORITHMS, algorithmOf, byPolicy, int, isLearned, METRIC_HELP, metricName, num, pct, policyName, SCENARIOS, scenarioName, shortPolicy } from '../lib/format';
import type { Cell, Evaluation, Stat } from '../lib/types';

export default function EvaluationPage() {
  const data = useApi<Evaluation>('evaluation');
  return (
    <>
      <PageHead title="Evaluation">How the nine trained policies do on episodes they never saw, next to simple scripted baselines.</PageHead>
      <Load from={data} height={560}>{(e) => <Results e={e} />}</Load>
    </>
  );
}

const RATES = new Set(['interception_rate', 'breach_rate', 'unresolved_rate', 'intruder_failure_rate', 'weighted_protection_score', 'asset_protection_rate', 'coordination_efficiency']);

function Results({ e }: { e: Evaluation }) {
  const [scenario, setScenario] = useState('standard'), [metric, setMetric] = useState('weighted_protection_score'), [show, setShow] = useState<'all' | 'learned'>('all');
  const cell = (p: string, s: string) => e.cells.find((c) => c.policy === p && c.scenario === s) as Cell;
  const policies = [...e.policies].sort(byPolicy).filter((p) => show === 'all' || isLearned(p));
  const fmt = (v: number | null) => (RATES.has(metric) ? pct(v) : num(v, 1));
  const top = Math.max(...e.cells.map((c) => (c.metrics[metric].mean ?? 0) + (c.metrics[metric].half ?? 0)), 0.01);
  const max = RATES.has(metric) ? 1 : top;
  return (
    <>
      <Verdict e={e} />
      <Section title="Policies on one scenario" source="simulated"
        note={`${SCENARIOS[scenario][1]} ${e.episodes_per_cell} episodes per policy, seeds ${int(e.seed_start)} to ${int(e.seed_start + e.episodes_per_cell - 1)}, the same episodes for every policy.`}
        actions={<><Select label="Scenario" value={scenario} onChange={setScenario} options={e.scenarios.map((s) => [s, scenarioName(s)])} /><div className="self-end"><Tabs label="Policies shown" value={show} onChange={setShow} options={[['all', 'With baselines'], ['learned', 'Learned only']]} /></div></>}>
        <div className="panel p-4">
          <OutcomeLegend />
          <div className="mt-3 overflow-x-auto" tabIndex={0} role="region" aria-label="Outcomes by policy"><table className="data min-w-[44rem]">
            <thead><tr><th>Policy</th><th className="w-[38%]">Outcome of each intruder</th><th>Intercepted</th><th><span className="inline-flex items-center gap-1">Weighted protection <Help label="weighted protection" text={METRIC_HELP.weighted_protection_score} /></span></th><th>Defender failures</th><th><span className="sr-only">Replay</span></th></tr></thead>
            <tbody>{policies.map((p) => {
              const m = cell(p, scenario).metrics;
              return <tr key={p}><td className="font-medium whitespace-nowrap"><Dot p={p} />{policyName(p)}</td><td><OutcomeBar values={OUTCOMES.map(([k]) => m[k].mean ?? 0)} /></td><td>{pct(m.interception_rate.mean)}</td><td><Range s={m.weighted_protection_score} f={pct} /></td><td>{num(m.defender_failures.mean, 1)}</td><td><Link className="underline underline-offset-2" to={`/replay?id=${p}__${scenario}__${e.seed_start}`}>Replay</Link></td></tr>;
            })}</tbody>
          </table></div>
        </div>
        <p className="prose-body mt-3 text-sm">± is a 95% interval over test episodes for one trained network. It does not cover the spread you would see from training again with another seed: each recipe was trained once.</p>
      </Section>

      <Section title="Every policy, every scenario" source="simulated" note="Darker cells are higher values." actions={<Select label="Metric" value={metric} onChange={setMetric} options={e.metrics.map((m) => [m, metricName(m)])} />}>
        <div className="panel overflow-x-auto p-4" tabIndex={0} role="region" aria-label="Scores by policy and scenario"><table className="w-full min-w-[46rem] border-separate border-spacing-0.5 text-sm tabular-nums">
          <thead><tr><th className="pr-3 text-left font-medium text-muted">{metricName(metric)}</th>{e.scenarios.map((s) => <th key={s} className="px-1 pb-1 font-medium text-muted" title={SCENARIOS[s][1]}>{scenarioName(s)}</th>)}</tr></thead>
          <tbody>{policies.map((p) => <tr key={p}><th scope="row" className="pr-3 text-left font-medium whitespace-nowrap"><Dot p={p} />{policyName(p)}</th>{e.scenarios.map((s) => {
            const v = cell(p, s).metrics[metric], k = v.mean == null ? 0 : v.mean / max;
            return <td key={s} className="rounded-sm p-0 text-center"><div className="rounded-sm px-1 py-2" title={`${policyName(p)}, ${scenarioName(s)}: ${fmt(v.mean)}${v.half ? ` ± ${fmt(v.half)}` : ''} (n = ${v.n})`} style={{ background: `color-mix(in oklab, var(--s1) ${Math.round(k * 60)}%, var(--raised))` }}>{fmt(v.mean)}</div></td>;
          })}</tr>)}</tbody>
        </table></div>
        <div className="mt-4"><a className="btn" href={apiUrl('export/evaluation.csv')} download><Download size={14} aria-hidden /> All {int(e.total_episodes)} episodes as CSV</a></div>
      </Section>

      <Section title="Earlier recorded evaluations" source="recorded" note="Kept from the original research. They used other seeds and an evaluator that is no longer in the source tree, so they are not comparable with the tables above.">
        <div className="panel overflow-x-auto" tabIndex={0} role="region" aria-label="Earlier evaluations"><table className="data">
          <thead><tr><th>Controller</th><th>Policy weights</th><th>Captures</th><th>Capture rate</th><th>Weighted protection</th></tr></thead>
          <tbody>{e.historical.map((h) => <tr key={h.id}><td className="font-medium">{h.mode === 'hybrid' ? 'Hybrid: policy plus scripted fallback' : 'Learned policy alone'}</td><td>{ALGORITHMS[h.algorithm]} {h.family === 'curriculum-250k' ? '250k' : '12k'}</td><td>{h.captures} of {h.intruders}</td><td>{pct(h.rate, 1)}</td><td>{num(h.weighted_protection)}</td></tr>)}</tbody>
        </table></div>
        <p className="prose-body mt-3 text-sm">Both hybrid rows caught exactly 69 of 90 although their networks differ, because a scripted pursuit rule took over when the network stalled. They measure the fallback, not learning.</p>
      </Section>
    </>
  );
}
const Dot = ({ p }: { p: string }) => <span className="mr-2 inline-block h-2.5 w-2.5 rounded-full" style={{ background: ALGO_COLOR[algorithmOf(p)] ?? 'var(--neutral)' }} />;
const Range = ({ s, f }: { s: Stat; f: (v: number | null) => string }) => <span className="whitespace-nowrap">{f(s.mean)}{s.half != null && <span className="text-muted"> ± {f(s.half)}</span>}</span>;

/** The headline is computed from the data, so it cannot drift from the results. */
export function verdict(e: Evaluation) {
  const m = (p: string, s: string, k: string) => e.cells.find((c) => c.policy === p && c.scenario === s)?.metrics[k]?.mean ?? 0;
  const wp = (p: string, s: string) => m(p, s, 'weighted_protection_score');
  const learned = e.policies.filter(isLearned);
  const beaten = e.scenarios.filter((s) => learned.every((p) => wp('pursuit', s) > wp(p, s)));
  const best = (s: string) => [...learned].sort((a, b) => wp(b, s) - wp(a, s))[0];
  const belowHover = learned.filter((p) => wp(p, 'standard') < wp('hover', 'standard'));
  /** Share of defender decisions that the safety filter changed (three defenders per decision step). */
  const filtered = (p: string, s = 'standard') => m(p, s, 'safety_interventions') / Math.max(1, 3 * m(p, s, 'episode_length'));
  return { beaten, best, wp, learned, belowHover, filtered, all: beaten.length === e.scenarios.length };
}
function Verdict({ e }: { e: Evaluation }) {
  const v = verdict(e), top = v.best('standard'), heavy = v.learned.filter((p) => v.filtered(p) > 0.4);
  return (
    <div className="prose-body mb-8 space-y-2 border-l-2 border-accent pl-4">
      <p>In the standard scenario the best learned policy, {policyName(top)}, reaches {pct(v.wp(top, 'standard'))} weighted protection; the scripted pursuit rule reaches {pct(v.wp('pursuit', 'standard'))}.{' '}
        {v.all ? 'The pursuit rule scores higher than every learned policy in all four scenarios.' : v.beaten.length ? `The pursuit rule scores higher than every learned policy in ${v.beaten.map(scenarioName).join(', ')}, but not everywhere.` : 'At least one learned policy matches or beats the pursuit rule in every scenario.'}</p>
      {v.belowHover.length > 0 && <p>{v.belowHover.length} of {v.learned.length} learned policies score below hovering in place ({pct(v.wp('hover', 'standard'))}).{/v3/.test(top) && ' The best ones began as copies of an actor trained to imitate the pursuit rule (DAgger warm start), so part of their skill is imitation.'}</p>}
      {heavy.length > 0 && <p>For {list(heavy.map(shortPolicy))}, the safety filter changed {pct(Math.min(...heavy.map((p) => v.filtered(p))))} to {pct(Math.max(...heavy.map((p) => v.filtered(p))))} of all defender decisions, so much of their flying is the filter’s.</p>}
    </div>
  );
}

const list = (xs: string[]) => (xs.length < 2 ? xs.join('') : `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]}`);
