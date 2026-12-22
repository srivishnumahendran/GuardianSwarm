import { useState } from 'react';
import { useSearchParams } from 'react-router';
import { LineChart, type Series } from '../components/LineChart';
import { Load, PageHead, Section, Tabs } from '../components/ui';
import type { Layer } from '../lab/commons';
import { Concepts } from '../lab/Concepts';
import { LiveTraining } from '../lab/LiveTraining';
import { Playground } from '../lab/Playground';
import { useApi } from '../lib/api';
import { duration, int, pct } from '../lib/format';
import type { Lab, LabScore } from '../lib/types';

const TABS = [['learn', 'Concepts'], ['play', 'Playground'], ['train', 'Train live'], ['results', 'Experiment']] as const;
type Tab = (typeof TABS)[number][0];
const NAMES: Record<string, string> = { coordinated: 'Coordinated rule', greedy: 'Greedy rule', random: 'Random moves', ippo: 'IPPO', mappo: 'MAPPO', bc: 'Behavioural cloning', dagger: 'DAgger' };
const INTRO: Record<Tab, string> = {
  learn: 'The ideas behind the research, each in a few sentences, most with something to try.',
  play: 'Agents share a grid and collect scattered items. Swap who makes the decisions and see what changes.',
  train: 'Set the rules, then watch agents learn from scratch in your browser.',
  results: 'A small experiment run for this site: four ways to train the same network, three seeds each.',
};

export default function LabPage() {
  const [params, setParams] = useSearchParams();
  const tab = (TABS.find(([t]) => t === params.get('tab'))?.[0] ?? 'learn') as Tab;
  const policies = useApi<Record<string, Layer[]>>(tab === 'play' ? 'lab_policies' : null), lab = useApi<Lab>(tab === 'results' ? 'lab' : null);
  return (
    <>
      <PageHead title="Learning lab">{INTRO[tab]}</PageHead>
      <div className="mb-8"><Tabs label="Lab section" value={tab} onChange={(t) => setParams({ tab: t })} options={TABS} /></div>
      {tab === 'learn' && <Concepts />}
      {tab === 'play' && <Load from={policies} height={480}>{(p) => <Playground policies={p} />}</Load>}
      {tab === 'train' && <LiveTraining />}
      {tab === 'results' && <Load from={lab} height={480}>{(l) => <Results lab={l} />}</Load>}
    </>
  );
}

const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
function Results({ lab }: { lab: Lab }) {
  const [agents, setAgents] = useState<'2' | '3' | '4' | '6'>('4');
  const methods = ['ippo', 'mappo', 'bc', 'dagger', 'coordinated', 'greedy', 'random'];
  const of = (m: string) => lab.results.filter((r) => r.method === m);
  const curves = (list: [string, string][], metric: string): Series[] => list.flatMap(([m, color]) => {
    const runs = of(m), n = runs[0]?.curve.length ?? 0;
    return n ? [{ name: `${NAMES[m]} (mean of ${runs.length} seeds)`, color, x: runs[0].curve.map((c) => c.step), y: Array.from({ length: n }, (_, i) => mean(runs.map((r) => r.curve[i][metric]))) }] : [];
  });
  const cell = (rows: LabScore[], k: 'collected' | 'steps' | 'collisions') => {
    const v = rows.map((r) => r[k]), f = (x: number) => (k === 'collected' ? pct(x, 1) : x.toFixed(1));
    return <>{f(mean(v))}{v.length > 1 && <span className="block text-xs text-muted">{f(Math.min(...v))} to {f(Math.max(...v))}</span>}</>;
  };
  const rl = of('ippo')[0], imitation = of('bc')[0];
  return (
    <>
      <Section className="!mt-0" title="Final scores" source="simulated" note={`100 unseen layouts per seed. Small figures give the range over three training seeds. Networks trained with 4 agents only.`}
        actions={<Tabs label="Team size" value={agents} onChange={setAgents} options={[['2', '2 agents'], ['3', '3'], ['4', '4'], ['6', '6']]} />}>
        <div className="panel overflow-x-auto" tabIndex={0} role="region" aria-label="Final scores"><table className="data">
          <thead><tr><th rowSpan={2}>Method</th><th colSpan={3}>Sampling actions</th><th colSpan={2}>Always the likeliest action</th></tr><tr><th>Collected</th><th>Steps</th><th>Blocked moves</th><th>Collected</th><th>Blocked moves</th></tr></thead>
          <tbody>{methods.map((m) => {
            const pick = (k: 'evaluation' | 'evaluation_sampled') => of(m).flatMap((r) => (r[k] ?? []).filter((e) => e.agents === +agents));
            const fixed = pick('evaluation'), sampled = pick('evaluation_sampled'), main = sampled.length ? sampled : fixed;
            return <tr key={m}><td className="font-medium">{NAMES[m]}</td><td>{cell(main, 'collected')}</td><td>{cell(main, 'steps')}</td><td>{cell(main, 'collisions')}</td><td>{sampled.length ? cell(fixed, 'collected') : 'n/a'}</td><td>{sampled.length ? cell(fixed, 'collisions') : 'n/a'}</td></tr>;
          })}</tbody></table></div>
        <p className="prose-body mt-3 text-sm">Every agent runs the same network. When it always takes its likeliest action, two agents facing each other can choose to block each other again and again. A little randomness lets one give way.</p>
      </Section>
      <Section title="Learning curves" source="simulated" note="Measured on 20 separate layouts, always taking the likeliest action.">
        <div className="grid gap-4 lg:grid-cols-2">
          <div className="panel p-4"><LineChart title="Learning from reward" series={curves([['ippo', 'var(--s1)'], ['mappo', 'var(--s2)']], 'collected')} xLabel="Environment steps" domain={[0, 1]} format={(v) => pct(v)} /></div>
          <div className="panel p-4"><LineChart title="Learning from a teacher" series={curves([['bc', 'var(--s4)'], ['dagger', 'var(--s3)']], 'collected')} xLabel="Environment steps" domain={[0, 1]} format={(v) => pct(v)} /></div>
        </div>
      </Section>
      <Section title="Budget" note={`Each reward-based run took ${int(rl.env_steps)} environment steps (about ${duration(mean([...of('ippo'), ...of('mappo')].map((r) => r.seconds)))} on one CPU core). Each imitation run took about ${duration(mean([...of('bc'), ...of('dagger')].map((r) => r.seconds)))} and used ${int(imitation.curve[imitation.curve.length - 1].labels)} teacher-labelled decisions or fewer.`}>
        <p className="prose-body text-sm">This environment is separate from the drone research. Results here say nothing about the drone policies.</p>
      </Section>
    </>
  );
}
