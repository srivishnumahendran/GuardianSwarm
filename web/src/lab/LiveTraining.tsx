import { Pause, Play, Square } from 'lucide-react';
import { useEffect, useMemo, useReducer, useRef, useState } from 'react';
import { LineChart } from '../components/LineChart';
import { Failure, Facts, Range, SourceTag } from '../components/ui';
import { int, pct } from '../lib/format';
import { Commons, Rng } from './commons';
import { Grid } from './Grid';
import { DEFAULTS, QLearner, stateOf, type Progress, type Settings } from './qlearn';

/** Really learns: tabular Q-learning in a web worker, evaluated on layouts it never trains on. */
export function LiveTraining() {
  const [s, setS] = useState<Settings>(DEFAULTS), [log, setLog] = useState<Progress[]>([]), [used, setUsed] = useState<Settings | null>(null);
  const [state, setState] = useState<'idle' | 'running' | 'done' | 'stopped' | 'failed'>('idle'), [q, setQ] = useState<Float32Array | null>(null);
  const [previous, setPrevious] = useState<{ log: Progress[]; s: Settings } | null>(null);
  const worker = useRef<Worker | null>(null);
  useEffect(() => () => worker.current?.terminate(), []);
  const start = () => {
    worker.current?.terminate();
    if (log.length > 1 && used) setPrevious({ log, s: used });
    setLog([]); setQ(null); setUsed(s); setState('running');
    const w = new Worker(new URL('./qlearn.worker.ts', import.meta.url), { type: 'module' });
    w.onmessage = ({ data }) => { if (data.progress) setLog((l) => [...l, data.progress]); if (data.q) setQ(data.q); if (data.done) setState('done'); };
    w.onerror = () => setState('failed');
    worker.current = w;
    w.postMessage(s);
  };
  const last = log[log.length - 1], set = (k: keyof Settings) => (v: number) => setS({ ...s, [k]: v });
  const describe = (x: Settings) => `${x.agents} agents, share ${x.share}, seed ${x.seed}`;
  const series = [
    ...(log.length ? [{ name: `This run (${describe(used!)})`, color: 'var(--s1)', x: log.map((p) => p.episode), y: log.map((p) => p.collected) }] : []),
    ...(previous ? [{ name: `Previous (${describe(previous.s)})`, color: 'var(--neutral)', dashed: true, x: previous.log.map((p) => p.episode), y: previous.log.map((p) => p.collected) }] : []),
  ];
  return (
    <div className="grid gap-8 md:grid-cols-[18rem_minmax(0,1fr)]">
      <div className="space-y-4">
        <Range label="Agents" value={s.agents} onChange={set('agents')} min={2} max={6} step={1} />
        <Range label="Shared reward" value={s.share} onChange={set('share')} min={0} max={1} step={0.25} format={(v) => (v === 0 ? 'each for itself' : v === 1 ? 'all shared' : pct(v))} />
        <Range label="Penalty for blocking" value={s.collisionCost} onChange={set('collisionCost')} min={0} max={0.5} step={0.05} format={(v) => v.toFixed(2)} />
        <Range label="Starting exploration ε" value={s.epsilon} onChange={set('epsilon')} min={0.02} max={1} step={0.02} format={(v) => pct(v)} />
        <Range label="Episodes" value={s.episodes} onChange={set('episodes')} min={500} max={6000} step={500} format={int} />
        <Range label="Random seed" value={s.seed} onChange={set('seed')} min={1} max={20} step={1} />
        <div className="flex gap-2"><button className="btn btn-primary flex-1" onClick={start} disabled={state === 'running'}><Play size={15} aria-hidden /> {log.length ? 'Train again' : 'Start training'}</button>
          {state === 'running' && <button className="btn" onClick={() => { worker.current?.terminate(); setState('stopped'); }}><Square size={14} aria-hidden /> Stop</button>}</div>
        <p className="text-sm text-muted">Runs on your device, usually in a few seconds. Agents share one table of values and learn only from their own reward.</p>
      </div>
      <div className="min-w-0">
        {state === 'failed' ? <Failure message="Training could not start in this browser." retry={start} /> : series.length ? (
          <LineChart title="Items collected on 20 unseen layouts" series={series} xLabel="Training episodes" domain={[0, 1]} format={(v) => pct(v)} height={250} />
        ) : <div className="flex h-64 items-center justify-center rounded-md border border-dashed border-line px-6 text-center text-sm text-muted">Press Start training. The learning curve appears here as the agents improve.</div>}
        <p role="status" className="mt-2 text-sm">{state === 'running' && last && `Learning… ${int(last.episode)} of ${int(used!.episodes)} episodes`}{state === 'done' && last && `Finished. From ${pct(log[0].collected)} collected before training to ${pct(last.collected)} after.`}{state === 'stopped' && 'Stopped early.'}</p>
        {last && <div className="mt-4"><Facts items={[['Collected', pct(last.collected)], ['Steps per layout', last.steps.toFixed(1)], ['Blocked moves', last.collisions.toFixed(1)], ['Exploration now', pct(last.epsilon)], ['Situations seen', int(last.states)]]} /></div>}
        {(state === 'done' || state === 'stopped') && q && used && <Watch q={q} s={used} />}
        <div className="mt-4"><SourceTag kind="simulated">Real learning, computed live. Results change with the seed.</SourceTag></div>
      </div>
    </div>
  );
}

function Watch({ q, s }: { q: Float32Array; s: Settings }) {
  const [playing, setPlaying] = useState(false), [layout, setLayout] = useState(0), [, redraw] = useReducer((n: number) => n + 1, 0);
  const run = useMemo(() => { const l = new QLearner(s); l.q = q; const env = new Commons(s.agents); return { l, env, obs: env.reset(4_000_000_100 + layout), rng: new Rng(9) }; }, [q, s, layout]);
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => { if (run.env.done) return setPlaying(false); run.obs = run.env.step(run.obs.map((o) => run.l.best(stateOf(o), run.rng))).obs; redraw(); }, 130);
    return () => clearInterval(id);
  }, [playing, run]);
  return (
    <div className="mt-6 border-t border-line pt-5"><h3 className="mb-3">Watch what it learned</h3>
      <div className="max-w-xs"><Grid env={run.env} label={`Learned policy at step ${run.env.t}, ${run.env.items.length} items left`} /></div>
      <div className="mt-3 flex gap-2"><button className="btn" onClick={() => { if (run.env.done) setLayout(layout + 1); setPlaying(!playing || run.env.done); }}>{playing && !run.env.done ? <><Pause size={15} aria-hidden /> Pause</> : <><Play size={15} aria-hidden /> Play</>}</button><button className="btn" onClick={() => setLayout(layout + 1)}>New layout</button></div></div>
  );
}
