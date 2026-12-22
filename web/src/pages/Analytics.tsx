import { Download } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { useSearchParams } from 'react-router';
import { LineChart, smooth, type Band, type Series } from '../components/LineChart';
import { Empty, Failure, Help, Load, Loading, PageHead, Range, Section, Select } from '../components/ui';
import { apiUrl, useApi } from '../lib/api';
import { ALGO_COLOR, ALGORITHMS, compact, duration, int, METRIC_HELP, metricName, num } from '../lib/format';
import type { Config, RunDetail, RunSummary } from '../lib/types';

const LOSSES = ['policy_loss', 'value_loss', 'q_loss', 'entropy', 'alpha', 'approx_kl', 'grad_norm', 'imitation_loss', 'pursuit_alignment', 'commands_away_fraction', 'value_target_mean', 'value_target_std', 'steps_per_second'];
const EPISODE = ['episode_return', 'interception_rate', 'weighted_protection_score', 'breach_rate', 'episode_length', 'defender_failures', 'collisions', 'safety_interventions', 'coordination_efficiency'];
const FAMILIES = { 'curriculum-250k': '250k curriculum', 'warm-start-12k': '12k warm start' } as const;

export default function Analytics() {
  const runs = useApi<RunSummary[]>('runs');
  return (
    <>
      <PageHead title="Training analytics">Six recorded training runs, plotted from their original logs. Drag across a chart to zoom. A metric appears only if the run logged it.</PageHead>
      <Load from={runs} height={500}>{(r) => <Workspace runs={r} />}</Load>
    </>
  );
}

function Workspace({ runs }: { runs: RunSummary[] }) {
  const [params, setParams] = useSearchParams();
  const known = (params.get('runs') ?? '').split(',').filter((id) => runs.some((r) => r.id === id));
  const fromUrl = params.has('runs') ? known : runs.filter((r) => r.family === 'curriculum-250k').map((r) => r.id);
  // The router applies URL changes as a transition, which would leave a ticked box unticked until the charts
  // re-render. Keep the choice locally so the box responds at once; follow the URL when it changes elsewhere.
  const [chosen, setChosen] = useState(fromUrl);
  const urlKey = fromUrl.join();
  useEffect(() => setChosen(urlKey ? urlKey.split(',') : []), [urlKey]);
  // Six fixed hooks: one per packaged run, loaded only when selected.
  const detail = [0, 1, 2, 3, 4, 5].map((i) => useApi<RunDetail>(runs[i] && chosen.includes(runs[i].id) ? `runs/${runs[i].id}` : null));
  const open = runs.map((r, i) => ({ r, d: detail[i] })).filter(({ r }) => chosen.includes(r.id));
  const ready = open.flatMap(({ d }) => (d.data ? [d.data] : []));
  const failed = open.find(({ d }) => d.error);
  const [window, setWindow] = useState(15), [loss, setLoss] = useState('policy_loss'), [episode, setEpisode] = useState('episode_return'), [val, setVal] = useState('weighted_protection_score');
  const toggle = (id: string) => {
    const next = chosen.includes(id) ? chosen.filter((c) => c !== id) : [...chosen, id];
    setChosen(next);
    setParams((p) => { p.set('runs', next.join(',')); return p; }, { replace: true });
  };

  const color = (s: RunSummary) => ALGO_COLOR[s.algorithm];
  const label = (s: RunSummary) => `${ALGORITHMS[s.algorithm]} ${s.family === 'curriculum-250k' ? '250k' : '12k'}`;
  const series = (table: 'updates' | 'episodes_data' | 'validation', metric: string, w: number): Series[] => ready.filter((d) => d[table][metric]).map((d) => ({
    name: label(d.summary), color: color(d.summary), dashed: d.summary.family === 'warm-start-12k', x: d[table].step as number[], y: smooth(d[table][metric] as (number | null)[], w),
  }));
  const has = (table: 'updates' | 'episodes_data' | 'validation', options: string[]) => options.filter((m) => ready.some((d) => d[table][m]));
  const bands: Band[] = ready.length > 0 && ready.every((d) => d.summary.curriculum) ? [{ from: 0, to: 50_000, label: '1 intruder' }, { from: 50_000, to: 100_000, label: '2 intruders' }, { from: 100_000, to: 250_000, label: 'Full task' }] : [];
  const memo = [detail.map((d) => d.data?.summary.id).join(), chosen.join()];
  const lossSeries = useMemo(() => series('updates', loss, window), [...memo, loss, window]);
  const epSeries = useMemo(() => series('episodes_data', episode, window), [...memo, episode, window]);
  const valSeries = useMemo(() => series('validation', val, 1), [...memo, val]);

  const summaries = open.map(({ r }) => r);
  const warnings = [
    new Set(summaries.map((s) => s.family)).size > 1 && 'These runs had different budgets, reward shaping and starting weights. Compare their shapes, not their values.',
    new Set(summaries.map((s) => s.seed)).size > 1 && 'These runs used different training seeds.',
    new Set(summaries.map((s) => s.torch)).size > 1 && 'These runs used different PyTorch versions and GPUs, so wall-clock time is not comparable.',
    new Set(summaries.map((s) => s.algorithm === 'mansac')).size > 1 && 'MANSAC optimises a different objective from IPPO and MAPPO, so its losses and entropy are on another scale.',
    summaries.length > 0 && 'Each algorithm has one training seed per recipe. A gap between curves can be luck, not a better algorithm.',
  ].filter(Boolean) as string[];

  return (
    <div className="grid gap-8 lg:grid-cols-[15rem_minmax(0,1fr)]">
      <aside className="space-y-5 lg:sticky lg:top-6 lg:self-start">
        {(Object.keys(FAMILIES) as (keyof typeof FAMILIES)[]).map((f) => (
          <fieldset key={f}><legend className="mb-1 text-sm font-medium">{FAMILIES[f]}</legend>
            {runs.filter((r) => r.family === f).map((r) => (
              <label key={r.id} className="flex min-h-9 items-center gap-2.5 text-sm">
                <input type="checkbox" checked={chosen.includes(r.id)} onChange={() => toggle(r.id)} />
                <svg width="18" height="4" aria-hidden><line x1="0" x2="18" y1="2" y2="2" stroke={color(r)} strokeWidth="3" strokeDasharray={f === 'warm-start-12k' ? '5 3' : undefined} /></svg>
                {ALGORITHMS[r.algorithm]} <span className="text-muted">seed {r.seed}</span>
              </label>))}
          </fieldset>
        ))}
        <Range label="Smoothing (log rows)" value={window} onChange={setWindow} min={1} max={51} step={2} />
      </aside>
      <div className="min-w-0">
        {failed && <Failure message={failed.d.error!} retry={failed.d.retry} />}
        {!open.length ? <Empty>Select at least one run.</Empty> : !ready.length && !failed ? <Loading height={480} /> : (
          <>
            {warnings.length > 0 && <ul className="mb-6 list-disc space-y-1 pl-5 text-sm text-muted">{warnings.map((w) => <li key={w}>{w}</li>)}</ul>}
            <Section className="!mt-0" title="Validation" source="recorded" note={`Every 10,240 steps in the 250k runs and every 3,072 in the 12k runs, the policy played ${[...new Set(summaries.map((s) => s.validation_episodes))].join(' or ')} full-task episodes. The best score picked the “best” checkpoint. With so few episodes the scores are noisy.`}
              actions={<Select label="Metric" value={val} onChange={setVal} options={has('validation', ['weighted_protection_score', 'interception_rate', 'mean_return', 'stage_interception_rate']).map((m) => [m, metricName(m)])} />}>
              <div className="panel p-4"><LineChart title={<Named metric={val} />} series={valSeries} xLabel="Environment steps" bands={bands} height={260} marks={ready.length === 1 ? [{ x: ready[0].summary.best_step, label: 'Selected checkpoint' }] : []} /></div>
            </Section>
            <Section title="Training episodes" source="recorded" note="Each point is a finished training episode. In the 250k runs the task gets harder at 50,000 and 100,000 steps, so a falling curve there is expected."
              actions={<Select label="Metric" value={episode} onChange={setEpisode} options={has('episodes_data', EPISODE).map((m) => [m, metricName(m)])} />}>
              <div className="panel p-4">{epSeries.length ? <LineChart title={<Named metric={episode} />} series={epSeries} xLabel="Environment steps" bands={bands} height={260} /> : <Empty>The selected runs did not log this metric.</Empty>}</div>
            </Section>
            <Section title="Optimisation" source="recorded" note={ready.some((d) => d.bucket > 1) ? `MANSAC logged thousands of updates, so each point averages ${ready.find((d) => d.bucket > 1)!.bucket} log rows. The CSV has every row.` : 'One point per logged update.'}
              actions={<Select label="Metric" value={loss} onChange={setLoss} options={has('updates', LOSSES).map((m) => [m, metricName(m)])} />}>
              <div className="panel p-4">{lossSeries.length ? <LineChart title={<Named metric={loss} />} series={lossSeries} xLabel="Environment steps" bands={bands} height={260} /> : <Empty>The selected runs did not log this metric.</Empty>}</div>
            </Section>
            <Section title="Run records" note="Recorded when each run was trained.">
              <div className="panel overflow-x-auto" tabIndex={0} role="region" aria-label="Run records"><table className="data">
                <thead><tr>{['Run', 'Steps', 'Updates', 'Episodes', 'Training time', 'Best validation', 'at step', 'Seed', 'PyTorch', 'GPU'].map((h) => <th key={h}>{h}</th>)}</tr></thead>
                <tbody>{summaries.map((s) => <tr key={s.id}><td className="font-medium whitespace-nowrap">{label(s)}</td><td>{int(s.steps)}</td><td>{int(s.updates)}</td><td>{int(s.episodes)}</td><td className="whitespace-nowrap">{duration(s.seconds)}</td><td>{num(s.best_validation, 3)}</td><td>{int(s.best_step)}</td><td>{s.seed}</td><td>{s.torch}</td><td className="whitespace-nowrap">{s.gpu}</td></tr>)}</tbody>
              </table></div>
              <div className="mt-4 flex flex-wrap gap-2">{summaries.flatMap((s) => (['updates', 'episodes', 'validation'] as const).map((t) => <a key={s.id + t} className="btn" href={apiUrl(`export/${s.id}.${t}.csv`)} download><Download size={14} aria-hidden /> {label(s)} {t}</a>))}</div>
            </Section>
            <Section title="Configuration" note="Settings exactly as recorded. Highlighted rows differ between the selected runs."><ConfigTable runs={ready} name={label} /></Section>
          </>
        )}
      </div>
    </div>
  );
}

const Named = ({ metric }: { metric: string }) => <span className="inline-flex items-center gap-1">{metricName(metric)}{METRIC_HELP[metric] && <Help label={metricName(metric)} text={METRIC_HELP[metric]} />}</span>;

function show(v: unknown): string {
  if (v == null) return 'not set';
  if (Array.isArray(v)) return v.length ? v.map((s) => `${String(s.name).replaceAll('_', ' ')} until ${compact(s.until_steps)}`).join('; ') : 'none';
  return typeof v === 'boolean' ? (v ? 'yes' : 'no') : String(v);
}
export function ConfigTable({ runs, name }: { runs: { summary: RunSummary; config: Config }[]; name: (s: RunSummary) => string }) {
  const [query, setQuery] = useState(''), [only, setOnly] = useState(false);
  const rows = (['env', 'train'] as const).flatMap((g) => [...new Set(runs.flatMap((r) => Object.keys(r.config[g])))].map((k) => {
    const values = runs.map((r) => show(r.config[g][k]));
    return { key: `${g}.${k}`, values, differs: new Set(values).size > 1 };
  })).filter((r) => r.key.includes(query.toLowerCase().trim()) && (!only || r.differs));
  return (
    <>
      <div className="mb-3 flex flex-wrap items-center gap-4"><input className="field max-w-64" type="search" placeholder="Filter settings, e.g. gamma" aria-label="Filter settings" value={query} onChange={(e) => setQuery(e.target.value)} />
        {runs.length > 1 && <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={only} onChange={() => setOnly(!only)} /> Only differences</label>}</div>
      {rows.length ? <div className="panel max-h-96 overflow-auto" tabIndex={0} role="region" aria-label="Run configuration"><table className="data">
        <thead className="sticky top-0 bg-panel"><tr><th>Setting</th>{runs.map((r) => <th key={r.summary.id}>{name(r.summary)}</th>)}</tr></thead>
        <tbody>{rows.map((r) => <tr key={r.key} className={r.differs ? 'bg-raised' : ''}><td className="font-mono text-[13px]">{r.key}</td>{r.values.map((v, i) => <td key={i} className="font-mono text-[13px] break-words">{v}</td>)}</tr>)}</tbody>
      </table></div> : <Empty>No setting matches.</Empty>}
    </>
  );
}
