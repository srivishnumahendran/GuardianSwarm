import { useMemo, useState, type ReactNode } from 'react';
import { Link } from 'react-router';
import { LineChart } from '../components/LineChart';
import { Range, SourceTag } from '../components/ui';
import { softmax } from './commons';

const xs = (a: number, b: number, n = 121) => Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1));
export const clipped = (ratio: number, adv: number, clip: number) => Math.min(ratio * adv, Math.min(Math.max(ratio, 1 - clip), 1 + clip) * adv);

function Returns() {
  const [g, set] = useState(0.9);
  const x = xs(0, 40, 41);
  return <Demo controls={<Range label="Discount γ" value={g} onChange={set} min={0.5} max={0.997} step={0.001} format={(v) => v.toFixed(3)} />} note={`A reward ${Math.round(1 / (1 - g))} steps away still carries about a third of its weight. The research runs used γ = 0.997 because a chase lasts hundreds of steps.`}>
    <LineChart title="Weight of a future reward" series={[{ name: 'γ^t', color: 'var(--s1)', x, y: x.map((t) => g ** t) }]} xLabel="Steps into the future" domain={[0, 1]} height={190} table={false} /></Demo>;
}
function Clip() {
  const [clip, setClip] = useState(0.2), [adv, setAdv] = useState(1);
  const x = xs(0.4, 1.8);
  const series = useMemo(() => [
    { name: 'PPO objective', color: 'var(--s1)', x, y: x.map((r) => clipped(r, adv, clip)) },
    { name: 'Without clipping', color: 'var(--neutral)', dashed: true, x, y: x.map((r) => r * adv) }], [clip, adv]);
  return <Demo controls={<><Range label="Clip range" value={clip} onChange={setClip} min={0.05} max={0.5} step={0.05} format={(v) => v.toFixed(2)} /><Range label="Advantage (was the action good?)" value={adv} onChange={setAdv} min={-1} max={1} step={0.5} format={String} /></>} note={adv > 0 ? 'The action was better than expected. Once it is a little more likely, the line goes flat, so there is nothing to gain by pushing further.' : adv < 0 ? 'The action was worse than expected. Making it less likely helps, but only up to the clip range.' : 'The action was as good as expected, so there is nothing to learn from it.'}>
    <LineChart title="Objective against policy change" series={series} xLabel="New probability ÷ old probability" height={190} table={false} /></Demo>;
}
function Temperature() {
  const [t, set] = useState(0.5);
  const q = [1.0, 0.8, 0.3, -0.2, -0.5], p = softmax(q, t), h = -p.reduce((a, v) => a + v * Math.log(v + 1e-12), 0);
  return <Demo controls={<Range label="Temperature α" value={t} onChange={set} min={0.05} max={3} step={0.05} format={(v) => v.toFixed(2)} />} note={`Entropy ${h.toFixed(2)} of a possible ${Math.log(5).toFixed(2)}. High α keeps options open. Low α commits to the best guess. SAC tunes α by itself; in the MANSAC run you can watch it shrink.`}>
    <div className="space-y-2">{p.map((v, i) => <div key={i} className="flex items-center gap-3 text-sm"><span className="w-28 shrink-0 text-muted">Action {i + 1}, value {q[i].toFixed(1)}</span><span className="h-4 rounded-r-sm bg-[var(--s1)]" style={{ width: `${v * 55}%`, minWidth: 2 }} /><span className="font-mono text-xs">{(v * 100).toFixed(0)}%</span></div>)}</div></Demo>;
}
/** A 5-armed bandit, simulated with a fixed seed. */
function Explore() {
  const [e, set] = useState(0.1);
  const { x, y } = useMemo(() => {
    const means = [0.2, 0.35, 0.5, 0.65, 0.8], runs = 200, steps = 200, sum = Array(steps).fill(0);
    let s = 12345; const rnd = () => ((s = (Math.imul(s, 1103515245) + 12345) & 0x7fffffff) / 0x7fffffff);
    for (let r = 0; r < runs; r++) { const n = Array(5).fill(0), v = Array(5).fill(0); for (let t = 0; t < steps; t++) { const a = rnd() < e ? Math.floor(rnd() * 5) % 5 : v.indexOf(Math.max(...v)); const w = rnd() < means[a] ? 1 : 0; n[a]++; v[a] += (w - v[a]) / n[a]; sum[t] += means[a]; } }
    return { x: sum.map((_, i) => i + 1), y: sum.map((v) => v / runs) };
  }, [e]);
  return <Demo controls={<Range label="Explore this often (ε)" value={e} onChange={set} min={0} max={1} step={0.05} format={(v) => `${Math.round(v * 100)}%`} />} note={`Five slot machines; the best pays 0.8. After 200 pulls the average choice pays ${y[199].toFixed(2)}. Never exploring locks in an early guess. Always exploring never uses what was learned.`}>
    <LineChart title="Expected payout, average of 200 simulated players" series={[{ name: 'Payout', color: 'var(--s1)', x, y }]} xLabel="Pulls" domain={[0, 1]} height={190} table={false} /></Demo>;
}
function Ctde() {
  const [phase, set] = useState<'train' | 'act'>('train');
  const box = (x: number, y: number, t: string, strong = false) => <g key={t + x}><rect x={x} y={y} width="78" height="26" rx="4" fill={strong ? 'var(--ink)' : 'var(--raised)'} stroke="var(--line)" /><text x={x + 39} y={y + 17} textAnchor="middle" fontSize="11" fill={strong ? 'var(--bg)' : 'var(--ink)'}>{t}</text></g>;
  return <Demo controls={<div className="flex gap-2"><button className="btn flex-1" aria-pressed={phase === 'train'} onClick={() => set('train')}>Training</button><button className="btn flex-1" aria-pressed={phase === 'act'} onClick={() => set('act')}>Acting</button></div>} note={phase === 'train' ? 'The critic sees all three observations (258 numbers) and tells each actor how well the team is placed.' : 'The critic is gone. Each actor decides from its own 86 numbers, so nothing has to be communicated.'}>
    <svg viewBox="0 0 300 175" className="w-full max-w-md" role="img" aria-label={phase === 'train' ? 'Three observations feed three actors and one shared critic' : 'Three observations feed three separate actors'}>
      {[0, 1, 2].map((i) => <g key={i}><path d={`M${50 + i * 100} 36V68`} stroke="var(--muted)" />{phase === 'train' && <path d={`M${50 + i * 100} 36 L150 128`} stroke="var(--accent)" strokeDasharray="4 3" />}{box(11 + i * 100, 10, `Observation ${i + 1}`)}{box(11 + i * 100, 68, `Actor ${i + 1}`)}</g>)}
      {phase === 'train' && box(111, 128, 'Critic', true)}
    </svg></Demo>;
}
function Drift() {
  const [e, set] = useState(0.03);
  const x = xs(0, 60, 61);
  return <Demo controls={<Range label="Chance of a mistake per step" value={e} onChange={set} min={0.005} max={0.1} step={0.005} format={(v) => `${(v * 100).toFixed(1)}%`} />} note="A simple model: after its first mistake, a cloned policy is somewhere the teacher never went and stays lost. DAgger asks the teacher about those places too, so one mistake costs one step.">
    <LineChart title="Chance of still being on course" series={[{ name: 'Cloning', color: 'var(--s2)', x, y: x.map((t) => (1 - e) ** t) }, { name: 'DAgger', color: 'var(--s1)', x, y: x.map((t) => (t ? 1 - e : 1)) }]} xLabel="Steps" domain={[0, 1]} height={190} table={false} /></Demo>;
}
const Demo = ({ controls, children, note }: { controls: ReactNode; children: ReactNode; note: string }) => (
  <div className="panel p-4"><div className="mb-4 max-w-xs space-y-3">{controls}</div>{children}<p className="mt-3 text-sm text-muted">{note}</p><div className="mt-3"><SourceTag kind="illustrative" /></div></div>
);

const A = ({ to, children }: { to: string; children: ReactNode }) => <Link className="text-accent underline underline-offset-2" to={to}>{children}</Link>;
const TOPICS: { id: string; title: string; body: ReactNode; demo?: ReactNode }[] = [
  { id: 'rl', title: 'Reinforcement learning and rewards', demo: <Returns />, body: <><p>An agent acts, the world changes, and a reward says how good that was. Nobody shows it the right answer. It has to find behaviour that earns the most reward over time.</p><p>Rewards that arrive later usually count for less. The discount γ sets how much less.</p></> },
  { id: 'obs', title: 'Observations and actions', body: <><p>An <b>observation</b> is what the agent can sense. An <b>action</b> is what it may do. In the drone research, each defender sees 86 numbers, such as its own motion, drones within sensor range, wind and nearby obstacles, and outputs four: sideways velocity in two directions, turn rate and climb rate.</p><p>An observation is rarely the whole truth. In fog, a defender sees half as far, and intruders outside that range simply vanish from its input. <A to="/methodology">See every input</A>.</p></> },
  { id: 'explore', title: 'Exploration and exploitation', demo: <Explore />, body: <p>To find something better, an agent has to try actions that look worse. Too little trying locks in a poor habit. Too much wastes what it already knows.</p> },
  { id: 'ac', title: 'Actor and critic', body: <><p>The <b>actor</b> chooses actions. The <b>critic</b> predicts how much reward will follow. If things turn out better than the critic predicted, the actor makes that action more likely. That gap is called the <b>advantage</b>.</p><p>The critic is only needed for training. All three research algorithms are actor-critic methods. <A to="/models">Their networks are in the registry</A>.</p></> },
  { id: 'ppo', title: 'PPO: small, safe steps', demo: <Clip />, body: <p>Learning from a batch of experience can push a policy too far and break it. Proximal Policy Optimisation removes the incentive to move far in one update by <b>clipping</b> its objective.</p> },
  { id: 'marl', title: 'Many agents at once', body: <><p>With several learners, each agent’s world includes the others, and they keep changing. A move that worked yesterday fails today because a teammate learned something new.</p><p>A shared reward raises a second problem: when the team succeeds, who earned it? Try <A to="/lab?tab=train">the shared reward slider</A> to see the trade-off.</p></> },
  { id: 'ctde', title: 'IPPO, MAPPO and centralised training', demo: <Ctde />, body: <><p><b>IPPO</b> runs PPO separately for each agent, and each critic sees only its own agent’s view. <b>MAPPO</b> gives the critic everyone’s view during training. The actors still act alone.</p><p>That is <b>centralised training, decentralised execution</b>.</p></> },
  { id: 'sac', title: 'SAC and MANSAC', demo: <Temperature />, body: <><p>Soft Actor-Critic rewards an agent for staying unpredictable as well as for doing well. It also learns from old experience in a replay buffer, while PPO throws its data away after each update.</p><p>MANSAC is this project’s name for its multi-agent version: three actors, each with a pair of critics that see everyone. Its validation scores were the lowest of the three algorithms, from one training run per recipe.</p></> },
  { id: 'imitation', title: 'Behavioural cloning and DAgger', demo: <Drift />, body: <><p><b>Behavioural cloning</b> copies a teacher from examples, with no reward. It struggles in situations the teacher never got into. <b>DAgger</b> lets the student act, then asks the teacher what it should have done there.</p><p>The 12k research runs began from a DAgger-trained actor. <A to="/lab?tab=results">Compare both methods in the small experiment</A>.</p></> },
  { id: 'eval', title: 'Training score is not the result', body: <><p>Three sets of episodes keep an experiment honest. <b>Training</b> episodes teach the policy. <b>Validation</b> episodes choose which checkpoint to keep. <b>Test</b> episodes are used once, at the end.</p><p>Picking the best of 25 noisy validation scores flatters the winner, so expect a lower test score. Repeating training with new seeds matters as well: one lucky run proves little. <A to="/evaluation">See the test results</A>.</p></> },
];
export function Concepts() {
  return (
    <div className="grid gap-10 lg:grid-cols-[13rem_minmax(0,1fr)]">
      <nav aria-label="Concepts" className="hidden lg:block"><ol className="sticky top-6 space-y-0.5 text-sm">{TOPICS.map((t) => <li key={t.id}><a href={`#${t.id}`} className="block rounded px-2 py-1.5 text-muted hover:bg-raised hover:text-ink">{t.title}</a></li>)}</ol></nav>
      <div className="divide-y divide-line">{TOPICS.map((t) => (
        <section key={t.id} id={t.id} className={`grid scroll-mt-6 gap-6 py-8 first:pt-0 ${t.demo ? 'xl:grid-cols-[1fr_1.15fr]' : ''}`}><div className="max-w-[62ch]"><h2 className="mb-3">{t.title}</h2><div className="space-y-3 leading-relaxed text-muted [&_b]:font-medium [&_b]:text-ink">{t.body}</div></div>{t.demo}</section>))}
      </div>
    </div>
  );
}
