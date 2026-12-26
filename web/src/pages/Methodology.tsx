import type { ReactNode } from 'react';
import { Facts, Load, PageHead, Section } from '../components/ui';
import { useApi } from '../lib/api';
import { duration, int } from '../lib/format';
import type { Environment, Evaluation, Health, Provenance, Reproduction } from '../lib/types';
import { num, policyName } from '../lib/format';

const OBS: [string, number, string][] = [
  ['Own position and velocity', 6, 'World coordinates, scaled to the flight volume.'], ['Five other drones', 35, 'Relative position, relative velocity and a visible flag. All zeros when out of range.'],
  ['Five sites', 20, 'Relative position and value.'], ['Weather and wind', 8, 'Weather type and the current wind vector.'], ['Time and identity', 4, 'Share of time used, and which defender this is.'],
  ['Three nearest obstacles', 12, 'Direction and distance to the closest surfaces.'], ['Active flag', 1, 'Zero once this defender is out.'],
];
const REWARD: [string, string, string][] = [
  ['Interception', '+5 × value ÷ 5', 'Given to every defender.'], ['Breach', '−5 × value ÷ 5', 'Charged to every defender.'], ['Own flight failure', '−3', 'Collision or leaving the flight volume.'],
  ['All defenders lost', '−3 and the value still at risk', 'Stops crashing from being a way out.'], ['Closing distance', '0.12 or 0.03 per metre', 'Toward the nearest visible intruder, from the defender’s own movement. 0.12 in the 250k runs, 0.03 in the 12k runs.'],
  ['Predicted approach', '0.015 per metre', 'Toward where a visible intruder will be in 1.5 s.'], ['Hazard proximity', 'up to −0.03 each', 'Near buildings, the ground, the edge or the ceiling.'], ['Time and effort', '−0.002 each', 'Every step.'], ['Safety correction', '−0.012 × size', 'When the safety filter changes an action.'],
];
const LIMITS = [
  'One training seed per recipe. Differences between algorithms may be chance.',
  'The 250k and 12k runs differ in budget, reward shaping and starting weights, so they are not a controlled comparison.',
  'A safety filter keeps defenders inside a flight corridor. It is active for every policy and baseline, so results describe the policy plus the filter.',
  'The 250k runs trained in exactly this simulator code. The 12k runs trained in an earlier revision that was not kept; only their inputs are confirmed unchanged, so their results may differ from the original.',
  'Checkpoints were chosen on 10 or 12 validation episodes, which is noisy.',
  'Rain and fog only shorten sensor range, and buildings do not block sight.',
  'Attitude was not recorded. The slight lean of the drones in replays is drawn from their velocity.',
];
const Table = ({ head, rows }: { head: string[]; rows: ReactNode[][] }) => <div className="panel overflow-x-auto" tabIndex={0} role="region" aria-label={`Table: ${head.join(", ")}`}><table className="data"><thead><tr>{head.map((h) => <th key={h}>{h}</th>)}</tr></thead><tbody>{rows.map((r, i) => <tr key={i}>{r.map((c, k) => <td key={k} className={k ? 'text-muted' : 'font-medium'}>{c}</td>)}</tr>)}</tbody></table></div>;

export default function Methodology() {
  const env = useApi<Environment>('environment'), evaluation = useApi<Evaluation>('evaluation'), prov = useApi<Provenance>('provenance'), repro = useApi<Reproduction>('reproduction'), health = useApi<Health>('health');
  return (
    <>
      <PageHead title="Methodology">What was simulated, what the agents sense and earn, how they were tested, and where the evidence stops.</PageHead>
      <Flow />
      <Section title="Environment">
        <Load from={env}>{(e) => <Facts items={[['Flight volume', `${e.bounds.x * 2} × ${e.bounds.y * 2} × ${e.bounds.z[1]} m`], ['Defenders', '3, trained'], ['Intruders', '1 to 3, scripted'], ['Sites and buildings', `${e.assets.length} and ${e.buildings.length}`], ['Physics', `${e.physics_hz} Hz, PyFlyt on PyBullet`], ['Decisions', `${e.decision_hz} per second`], ['Time limit', `${e.max_seconds} s`], ['Interception', `within ${e.capture_radius} m`], ['Breach', `within ${e.target_radius} m of a site`]]} />}</Load>
      </Section>
      <div className="grid gap-x-8 xl:grid-cols-2">
        <Section title="What a defender senses" note="86 numbers, each scaled to between −1 and 1. A defender is never told which site an intruder is aiming for."><Table head={['Input', 'Numbers', 'Meaning']} rows={OBS} /></Section>
        <Section title="What it earns" note="Reward version 4, used by all six runs. Shaping terms are practical hints, not a guarantee."><Table head={['Term', 'Amount', 'Detail']} rows={REWARD} /></Section>
      </div>
      <Section title="Test protocol">
        <Load from={evaluation}>{(e) => <div className="prose-body space-y-3"><p>Training, validation and test episodes use separate seed ranges. Validation picks the checkpoint; test seeds start at {int(e.seed_start)}.</p><p>For this release, all {e.policies.length} controllers replayed the same {e.episodes_per_cell} test episodes in each of {e.scenarios.length} scenarios: {int(e.total_episodes)} episodes in total. They ran the original weights, with hashes checked first, in the simulator code packaged with the project. Learned policies always took their mean action.</p><p>The baselines use the same environment settings as the learned policies, including the safety filter.</p></div>}</Load>
      </Section>
      <Section title="Reproduction check" source="simulated" note="Recorded episodes re-run with the packaged weights in today’s simulator code. Every re-run is shown, whether it matched or not.">
        <Load from={repro}>{(r) => <Repro r={r} />}</Load>
      </Section>
      <Section title="Known limits"><ul className="prose-body list-disc space-y-1.5 pl-5">{LIMITS.map((l) => <li key={l}>{l}</li>)}</ul></Section>
      <Section title="Three kinds of data"><Table head={['Label', 'What it means']} rows={[['Recorded', 'Read from the original training logs and evaluation files.'], ['Simulated', 'Made for this studio by running the original weights in the project’s simulator, or by the lab’s own small experiment. The original project kept no replay files, so every replay is in this group.'], ['Illustrative', 'Computed from a formula to explain an idea.']]} /></Section>
      <Section title="Data integrity" note="Each data file’s SHA-256 is listed, so a copy can be checked against this release.">
        <Load from={prov}>{(p) => <details className="panel p-4"><summary className="text-sm font-medium">{Object.keys(p.data_files).length} data files, {p.checkpoints} supported and {p.archived_checkpoints} archived checkpoints</summary><div className="mt-3 max-h-80 overflow-auto" tabIndex={0} role="region" aria-label="File hashes"><table className="data font-mono !text-xs"><tbody>{Object.entries(p.data_files).map(([f, h]) => <tr key={f}><td>{f}</td><td className="break-all text-muted">{h}</td></tr>)}</tbody></table></div></details>}</Load>
      </Section>
      <Section title="System"><Load from={health} height={80}>{(h) => <Facts items={[['Service', h.status === 'ok' ? 'Running' : h.status], ['Version', h.version], ['Revision', <span key="r" className="font-mono text-[13px]">{h.revision.slice(0, 12)}</span>], ['Up for', duration(h.uptime_seconds)]]} />}</Load></Section>
    </>
  );
}

function Flow() {
  const steps = [['Simulator', 'PyFlyt physics, scripted intruders'], ['Training', 'IPPO, MAPPO or MANSAC'], ['Validation', 'Pick the best checkpoint'], ['Test', 'Unseen seeds, frozen weights'], ['Studio', 'Read-only records in your browser']];
  return <ol className="grid gap-px overflow-hidden rounded-lg border border-line bg-line sm:grid-cols-5">{steps.map(([t, d]) => <li key={t} className="bg-panel p-4"><b className="font-medium">{t}</b><p className="mt-1 text-sm text-muted">{d}</p></li>)}</ol>;
}

function Repro({ r }: { r: Reproduction }) {
  const same = r.episodes.filter((e) => e.match).length;
  return (
    <div className="space-y-4">
      <p className="prose-body">{same} of {r.episodes.length} archived test episodes of the 12k policies came out the same. Those policies trained in an earlier simulator revision, so differences are possible and are not hidden.</p>
      <Table head={['Policy', 'Seed', 'Recorded: caught, protection', 'Re-run: caught, protection', 'Same']} rows={r.episodes.map((e) => [policyName(e.policy), e.seed,
        `${e.recorded.interceptions}, ${num(e.recorded.weighted_protection)}`, `${e.reproduced.interceptions}, ${num(e.reproduced.weighted_protection)}`, e.match ? 'Yes' : 'No'])} />
      <p className="prose-body">{r.validation.filter((v) => Math.abs(v.recorded - v.reproduced) < 1e-6).length} of {r.validation.length} checkpoint-selection scores of the 250k policies came out the same, in the same simulator code. Training measured them on a GPU; this check ran on a CPU. Tiny numerical differences can change how a whole episode unfolds, which is the likely cause of a mismatch, though it is not proven.</p>
      <Table head={['Policy', 'Validation episodes', 'Recorded score', 'Re-run score', 'Same']} rows={r.validation.map((v) => [policyName(v.policy), v.episodes, num(v.recorded, 3), num(v.reproduced, 3), Math.abs(v.recorded - v.reproduced) < 1e-6 ? 'Yes' : 'No'])} />
    </div>
  );
}
