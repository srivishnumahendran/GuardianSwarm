import type { Algorithm } from './types';

export const int = (v: number) => Math.round(v).toLocaleString('en');
export const pct = (v: number | null | undefined, digits = 0) => (v == null ? 'n/a' : `${(v * 100).toFixed(digits)}%`);
export const num = (v: number | null | undefined, digits = 2) => (v == null ? 'n/a' : v.toFixed(digits));
export const bytes = (v: number) => (v > 1e6 ? `${(v / 1e6).toFixed(2)} MB` : `${Math.round(v / 1e3)} kB`);
export const duration = (s: number) => (s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min` : s >= 60 ? `${Math.floor(s / 60)} min ${Math.round(s % 60)} s` : `${s.toFixed(1)} s`);
export function compact(v: number) {
  const a = Math.abs(v);
  if (a >= 1e6) return `${+(v / 1e6).toFixed(1)}M`;
  if (a >= 1e4) return `${+(v / 1e3).toFixed(1)}K`;
  if (a > 0 && a < 0.001) return v.toExponential(1);
  return String(+v.toPrecision(3));
}
export const ALGORITHMS: Record<Algorithm, string> = { ippo: 'IPPO', mappo: 'MAPPO', mansac: 'MANSAC' };
/** Colour follows the algorithm everywhere. */
export const ALGO_COLOR: Record<string, string> = { ippo: 'var(--s1)', mappo: 'var(--s2)', mansac: 'var(--s3)' };

const VARIANT: Record<string, string> = {
  v1: 'best of 250k', v2: 'end of 250k', v3: 'warm start, 12k',
};
/** Short, consistent policy names derived from checkpoint ids. */
export function policyName(id: string) {
  const m = /^(ippo|mappo|mansac)_(v\d)/.exec(id);
  if (m) return `${ALGORITHMS[m[1] as Algorithm]} ${m[2]}, ${VARIANT[m[2]]}`;
  return { pursuit: 'Rule-based pursuit', random: 'Random actions', hover: 'Hover in place' }[id] ?? id;
}
export const shortPolicy = (id: string) => /^(ippo|mappo|mansac)_(v\d)/.test(id) ? id.split('_').slice(0, 2).join(' ').replace(/^\w+/, (a) => a.toUpperCase()) : { pursuit: 'Pursuit', random: 'Random', hover: 'Hover' }[id] ?? id;
export const isLearned = (id: string) => /^(ippo|mappo|mansac)_/.test(id);
export const algorithmOf = (id: string) => id.split('_')[0];
/** Learned policies first, in registry order, then baselines. */
export const byPolicy = (a: string, b: string) => rank(a) - rank(b);
const ORDER = ['ippo_v1', 'ippo_v2', 'ippo_v3', 'mappo_v1', 'mappo_v2', 'mappo_v3', 'mansac_v1', 'mansac_v2', 'mansac_v3', 'pursuit', 'random', 'hover'];
const rank = (id: string) => ORDER.findIndex((o) => id.startsWith(o));

export const SCENARIOS: Record<string, [string, string]> = {
  standard: ['Standard', 'Random weather, starts from the south edge, direct flight. The training distribution.'],
  fog: ['Fog', 'Sensor range halved to 32.5 m. Fog was seen in training.'],
  gusty: ['Gusty wind', 'Strong, varying wind. Seen in training.'],
  unseen_spawns: ['Unseen starts', 'Intruders start from the east, west or north. Never seen in training.'],
  weave: ['Weaving', 'Scripted sideways motion. Never seen in training.'],
  target_switch: ['Target switch', 'Each intruder changes destination once. Never seen in training.'],
  evasive: ['Evasive', 'Scripted avoidance of nearby defenders. Never seen in training.'],
};
export const scenarioName = (id: string) => SCENARIOS[id]?.[0] ?? id;

const METRIC: Record<string, string> = {
  mean_return: 'Mean episode return', policy_loss: 'Actor (policy) loss', value_loss: 'Critic (value) loss', q_loss: 'Critic (Q) loss',
  entropy: 'Policy entropy', approx_kl: 'Approximate KL divergence', grad_norm: 'Gradient norm', alpha: 'Entropy temperature α',
  steps_per_second: 'Training throughput (steps/s)', imitation_loss: 'Imitation loss', interception_rate: 'Interception rate',
  pursuit_alignment: 'Alignment with pursuit direction', commands_away_fraction: 'Commands pointing away from nearest intruder',
  value_target_mean: 'Value target mean', value_target_std: 'Value target spread', episode_return: 'Episode return', episode_length: 'Episode length (decisions)',
  weighted_protection_score: 'Weighted protection', breach_rate: 'Breach rate', unresolved_rate: 'Unresolved rate', intruder_failure_rate: 'Intruder failure rate',
  defender_failures: 'Defender flight failures', collisions: 'Collisions', safety_interventions: 'Safety filter interventions', coordination_efficiency: 'Coordination efficiency (proxy)',
  stage_interception_rate: 'Interception rate in current stage', asset_protection_rate: 'Asset protection rate', mean_interception_seconds: 'Mean time to interception (s)',
  elapsed_seconds: 'Elapsed time (s)',
};
export const metricName = (id: string) => METRIC[id] ?? id.replaceAll('_', ' ');
export const METRIC_HELP: Record<string, string> = {
  weighted_protection_score: 'Value of intercepted targets divided by the value of all targets. Failed and unresolved intruders stay in the denominator.',
  coordination_efficiency: 'Share of eligible steps where defenders were not all nearest to the same intruder. A proxy; it does not prove learned coordination.',
  interception_rate: 'Intruders that came within 3 m of a defender, divided by intruders at the start. An abstract proximity event.',
  approx_kl: 'How far the policy moved in one update. PPO stops an update early when this grows too large.',
  entropy: 'How spread out the policy’s action distribution is. It usually falls as the policy commits.',
  safety_interventions: 'Decisions where the flight-safety filter changed the policy’s action.',
  alpha: 'Weight of the entropy bonus in SAC. It is learned, and shrinks when enough exploration is happening.',
  asset_protection_rate: 'Share of the five sites never breached. It can look high when intruders crash or time out.',
  mean_interception_seconds: 'Averaged only over episodes with at least one interception.',
  value_loss: 'Critic error. Runs that normalise value targets are not on the same scale as runs that do not.',
};
