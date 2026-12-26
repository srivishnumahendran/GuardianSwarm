import { Pause, Play, RotateCcw, SkipForward } from 'lucide-react';
import { useEffect, useMemo, useReducer, useRef, useState } from 'react';
import { Facts, Range, Select, SourceTag, Tabs } from '../components/ui';
import { argmax, Commons, ITEMS, logits, MAX_STEPS, Rng, scripted, softmax, type Layer, type Scripted } from './commons';
import { Grid } from './Grid';

type Policies = Record<string, Layer[]>;
const CONTROLLERS = [
  ['coordinated', 'Scripted: coordinated claims'], ['greedy', 'Scripted: everyone takes the nearest'], ['random', 'Scripted: random moves'],
  ['ippo', 'Trained: IPPO'], ['mappo', 'Trained: MAPPO'], ['bc', 'Trained: behavioural cloning'], ['dagger', 'Trained: DAgger'],
] as const;
const ABOUT: Record<string, string> = {
  coordinated: 'A hand-written rule. Agents claim items so that no two chase the same one. It can see the whole grid.',
  greedy: 'A hand-written rule. Each agent walks to its nearest item and ignores the others, so agents often chase the same item and block each other.',
  random: 'Uniformly random moves: the floor any learner should beat.',
  ippo: 'A small neural network trained with PPO. During training, its critic saw only what one agent sees.',
  mappo: 'The same network, but during training its critic saw every agent’s observation.',
  bc: 'The network copied the coordinated rule from recorded examples. It never saw a reward.',
  dagger: 'Like cloning, but the rule also labelled the situations the network got itself into.',
};
const ACTIONS = ['Stay', 'Up', 'Down', 'Right', 'Left'];

export function pickAction(row: number[], mode: 'sampled' | 'argmax', rng: Rng) {
  const z = row;
  if (mode === 'argmax') return argmax(z);
  const u = rng.random();
  let c = 0;
  const p = softmax(z);
  for (let a = 0; a < p.length; a++) { c += p[a]; if (u < c) return a; }
  return p.length - 1;
}

export function Playground({ policies }: { policies: Policies }) {
  const [controller, setController] = useState('ippo'), [agents, setAgents] = useState(4), [seed, setSeed] = useState(1), [mode, setMode] = useState<'sampled' | 'argmax'>('sampled');
  const [playing, setPlaying] = useState(false), [rate, setRate] = useState(6), [, redraw] = useReducer((n: number) => n + 1, 0);
  const trained = controller in policies;
  const run = useMemo(() => { const env = new Commons(agents); const obs = env.reset(seed); return { env, obs, rng: new Rng(seed + 5_000_000) }; }, [agents, seed, controller, mode]);
  const live = useRef(run);
  live.current = run;
  const step = () => {
    const r = live.current;
    if (r.env.done) return setPlaying(false);
    const a = trained ? r.obs.map((o) => pickAction(logits(policies[controller], o), mode, r.rng)) : scripted(r.env, controller as Scripted, r.rng);
    r.obs = r.env.step(a).obs;
    redraw();
  };
  useEffect(() => { if (!playing) return; const id = setInterval(step, 1000 / rate); return () => clearInterval(id); }, [playing, rate, run]);
  const restart = () => { run.obs = run.env.reset(seed); run.rng = new Rng(seed + 5_000_000); redraw(); };
  const probs = trained ? softmax(logits(policies[controller], run.obs[0])) : null;
  const { env } = run;
  return (
    <div className="grid gap-8 md:grid-cols-[minmax(0,34rem)_minmax(16rem,22rem)] lg:gap-12">
      <div>
        <Grid env={env} label={`Grid with ${env.n} agents and ${env.items.length} items left at step ${env.t}`} />
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <button className="btn btn-primary w-24" onClick={() => { if (env.done) restart(); setPlaying(!playing); }}>{playing && !env.done ? <><Pause size={15} aria-hidden /> Pause</> : <><Play size={15} aria-hidden /> Play</>}</button>
          <button className="btn" onClick={() => { setPlaying(false); step(); }} disabled={env.done}><SkipForward size={15} aria-hidden /> Step</button>
          <button className="btn" onClick={() => { setPlaying(false); restart(); }}><RotateCcw size={15} aria-hidden /> Restart</button>
        </div>
        <p role="status" className="mt-2 min-h-5 text-sm text-muted">{env.done ? (env.items.length ? `Time is up with ${env.items.length} items left.` : `Cleared in ${env.t} steps.`) : 'Agents in a red ring just blocked each other.'}</p>
      </div>
      <div className="space-y-4">
        <Select label="Who decides?" value={controller} onChange={(v) => { setController(v); setPlaying(false); }} options={CONTROLLERS} />
        <p className="text-sm text-muted">{ABOUT[controller]}</p>
        {trained && <div><div className="mb-1 text-xs font-medium text-muted">Choosing an action</div><Tabs label="Choosing an action" value={mode} onChange={setMode} options={[['sampled', 'Sample'], ['argmax', 'Always likeliest']]} />
          <p className="mt-1.5 text-sm text-muted">{mode === 'sampled' ? 'Draws from the policy’s probabilities. Chance breaks ties between identical agents.' : 'Identical agents make identical choices, so two can block each other forever.'}</p></div>}
        <Range label="Agents" value={agents} onChange={setAgents} min={2} max={6} step={1} />
        <Range label="Layout seed" value={seed} onChange={setSeed} min={1} max={50} step={1} />
        <Range label="Steps per second" value={rate} onChange={setRate} min={1} max={20} step={1} />
        {trained && agents !== 4 && <p className="text-sm text-muted">The network trained with 4 agents, so this tests how well it generalises.</p>}
        <Facts items={[['Step', `${env.t} of ${MAX_STEPS}`], ['Collected', `${ITEMS - env.items.length} of ${ITEMS}`], ['Blocked moves', String(env.collisions)]]} />
        {probs && <div><div className="mb-1.5 text-xs font-medium text-muted">What agent 1 is thinking</div>{probs.map((p, i) => <div key={i} className="mb-1 flex items-center gap-2 text-xs"><span className="w-9">{ACTIONS[i]}</span><span className="h-2 rounded-sm bg-[var(--s1)]" style={{ width: `${p * 60}%`, minWidth: 1 }} /><span className="font-mono">{(p * 100).toFixed(0)}%</span></div>)}</div>}
        <SourceTag kind="simulated">{trained ? 'Trained network running live in your browser' : 'Scripted rule running live in your browser'}</SourceTag>
      </div>
    </div>
  );
}
