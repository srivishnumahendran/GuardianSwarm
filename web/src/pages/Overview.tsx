import { ArrowRight, Pause, Play } from 'lucide-react';
import { lazy, Suspense, useEffect } from 'react';
import { Link } from 'react-router';
import { LAYERS } from '../components/layers';
import { OutcomeBar, OutcomeLegend, OUTCOMES } from '../components/OutcomeBar';
import { Load, Loading, Section, SourceTag } from '../components/ui';
import { useApi } from '../lib/api';
import { useClock } from '../lib/clock';
import { isLearned, pct, policyName } from '../lib/format';
import { endOf, markers } from '../lib/replay';
import type { Environment, Evaluation, Replay } from '../lib/types';
import { DEFAULT_REPLAY } from './defaults';

const Scene = lazy(() => import('../components/Scene'));

export default function Overview() {
  const evaluation = useApi<Evaluation>('evaluation');
  return (
    <>
      <div className="grid items-end gap-x-12 gap-y-5 lg:grid-cols-[1.25fr_1fr]">
        <h1 className="!text-[clamp(2rem,4.6vw,3.4rem)]">Three drones learn to work as a team. Watch how well they do.</h1>
        <div><p className="prose-body">GuardianSwarm is a research studio for multi-agent reinforcement learning. Replay simulated episodes in 3D, inspect how each policy was trained and tested, and train small agents yourself.</p>
          <div className="mt-4 flex flex-wrap gap-2"><Link className="btn btn-primary" to="/replay">Open the replay studio <ArrowRight size={15} aria-hidden /></Link><Link className="btn" to="/lab">Start learning</Link></div></div>
      </div>
      <Hero />
      <Section title="What the evaluation found" source="simulated" note="Each policy defends five sites against three scripted intruders. An interception means coming within 3 m; nothing is fired.">
        <Load from={evaluation} height={300}>{(e) => <Findings e={e} />}</Load>
      </Section>
      <Section title="Explore">
        <ul className="divide-y divide-line border-y border-line">{([
          ['/analytics', 'Training', 'Six original training logs: rewards, losses and validation scores, with every setting.'],
          ['/evaluation', 'Evaluation', 'Nine policies and three baselines on the same unseen episodes.'],
          ['/models', 'Models', 'Twenty checkpoints with architecture, origin and file hashes.'],
          ['/lab', 'Learning lab', 'Ten core ideas, a cooperative playground, and learning that runs live in your browser.'],
          ['/methodology', 'Methodology', 'The environment, the reward, the test protocol and the known limits.'],
        ] as const).map(([to, t, d]) => <li key={to}><Link to={to} className="group grid items-center gap-x-6 gap-y-0.5 py-3.5 sm:grid-cols-[11rem_1fr_auto]"><b className="font-semibold group-hover:underline">{t}</b><span className="text-muted">{d}</span><ArrowRight size={16} className="hidden text-muted transition-transform group-hover:translate-x-1 sm:block" aria-hidden /></Link></li>)}</ul>
      </Section>
    </>
  );
}

function Hero() {
  const replay = useApi<Replay>(`replays/${DEFAULT_REPLAY}`), env = useApi<Environment>('environment');
  const r = replay.data, e = env.data, clock = useClock(r ? endOf(r) : 0);
  const { toggle } = clock;
  useEffect(() => { if (r && !matchMedia('(prefers-reduced-motion: reduce)').matches) toggle(); }, [r]);
  return (
    <div className="panel relative mt-8 h-[46dvh] min-h-72 overflow-hidden lg:h-[56dvh]">
      {replay.error || env.error ? <div className="flex h-full items-center justify-center p-6 text-sm text-muted">The recorded episode could not be loaded.</div> : r && e ? (
        <Suspense fallback={<Loading height={400} label="Preparing the 3D view" />}><Scene className="absolute inset-0" replay={r} env={e} time={clock.ref} t={clock.t} markers={markers(r, e.assets.map((a) => a.name))} layers={{ ...LAYERS, labels: false }} view="perspective" selected={null} interactive={false} /></Suspense>
      ) : <Loading height={400} label="Loading replay" />}
      {r && <div className="absolute inset-x-3 bottom-3 flex flex-wrap items-center gap-x-4 gap-y-1 rounded-md bg-panel/90 px-3 py-2 text-xs">
        <button className="btn min-h-8 px-2" onClick={toggle} aria-label={clock.playing ? 'Pause replay' : 'Play replay'}>{clock.playing ? <Pause size={14} aria-hidden /> : <Play size={14} aria-hidden />}</button>
        <span className="font-mono">{clock.t.toFixed(1)} s</span><span><i className="mr-1.5 inline-block h-2.5 w-2.5 rounded-full bg-[var(--s1)]" />Defenders, trained</span><span><i className="mr-1.5 inline-block h-2.5 w-2.5 rotate-45 bg-[var(--s2)]" />Intruders, scripted</span>
        <span className="ml-auto"><SourceTag kind="simulated">{policyName(r.policy)}, seed {r.seed}</SourceTag></span></div>}
    </div>
  );
}

function Findings({ e }: { e: Evaluation }) {
  const std = e.cells.filter((c) => c.scenario === 'standard'), of = (p: string) => std.find((c) => c.policy === p)!;
  const score = (c: (typeof std)[number]) => c.metrics.weighted_protection_score.mean ?? 0;
  const best = std.filter((c) => isLearned(c.policy)).sort((a, b) => score(b) - score(a))[0];
  const rows = [of('pursuit'), best, of('hover')];
  return (
    <div className="grid gap-8 lg:grid-cols-[1fr_1.2fr]">
      <div className="space-y-3 leading-relaxed text-muted">
        <p>{score(of('pursuit')) > score(best) ? <b className="font-medium text-ink">A simple rule still wins. </b> : <b className="font-medium text-ink">The best learned policy edges out a simple rule. </b>}“Fly at the nearest intruder you can see” intercepts {pct(of('pursuit').metrics.interception_rate.mean)} of intruders and protects {pct(score(of('pursuit')))} of the sites’ value. The best learned policy, {policyName(best.policy)}, intercepts {pct(best.metrics.interception_rate.mean)} and protects {pct(score(best))}.</p>
        <p>Most learned policies do worse than simply hovering. The best began by imitating the pursuit rule. Training was short (12,000 to 250,000 steps) and each recipe was trained once, so these results describe this project’s runs, not the algorithms in general.</p>
        <Link className="inline-flex items-center gap-1.5 text-accent underline underline-offset-2" to="/evaluation">See every policy and scenario <ArrowRight size={14} aria-hidden /></Link>
      </div>
      <div className="panel space-y-4 p-4">{rows.map((c) => <div key={c.policy}><div className="mb-1 flex justify-between text-sm"><span className="font-medium">{policyName(c.policy)}</span><span className="text-muted">{pct(c.metrics.interception_rate.mean)} intercepted</span></div><OutcomeBar values={OUTCOMES.map(([k]) => c.metrics[k].mean ?? 0)} /></div>)}<OutcomeLegend /><p className="text-xs text-muted">Standard scenario, {e.episodes_per_cell} unseen episodes per policy.</p></div>
    </div>
  );
}
