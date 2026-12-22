import type { Replay } from './types';
import { nearestIndex } from '../components/LineChart';

export const AGENTS = ['Intruder 1', 'Intruder 2', 'Intruder 3', 'Defender 1', 'Defender 2', 'Defender 3'];
export const isDefender = (i: number) => i >= 3;
export const TEAM = { defender: 'var(--s1)', intruder: 'var(--s2)' };
export const agentColor = (i: number) => (isDefender(i) ? TEAM.defender : TEAM.intruder);
export const agentCode = (i: number) => `${isDefender(i) ? 'D' : 'I'}${(i % 3) + 1}`;

export const times = (r: Replay) => r.track.step.map((s) => s * r.dt);
export const endOf = (r: Replay) => r.track.step[r.track.step.length - 1] * r.dt;
export const aliveAt = (r: Replay, frame: number, agent: number) => (r.track.alive[frame] >> agent & 1) === 1;
/** Last frame at or before t, and the fraction of the way to the next one. */
export function locate(r: Replay, t: number): [number, number] {
  const steps = r.track.step, s = t / r.dt + 1e-6, last = steps.length - 1;
  if (s >= steps[last]) return [last, 0];
  let i = nearestIndex(steps, s);
  if (steps[i] > s) i--;
  i = Math.max(0, i);
  return [i, (s - steps[i]) / (steps[i + 1] - steps[i])];
}
/** Position in metres; interpolates between recorded frames only while the agent stays active. */
export function position(r: Replay, agent: number, frame: number, f = 0): [number, number, number] {
  const a = r.track.pos[frame], b = f > 0 && aliveAt(r, frame + 1, agent) ? r.track.pos[frame + 1] : a, k = agent * 3;
  return [0, 1, 2].map((d) => (a[k + d] + (b[k + d] - a[k + d]) * f) / 100) as [number, number, number];
}
export const speed = (r: Replay, agent: number, frame: number) => Math.hypot(...r.track.vel[frame].slice(agent * 3, agent * 3 + 3)) / 100;

const EVENTS: Record<string, string> = { interception: 'Interception', breach: 'Breach', flight_failure: 'Flight failure', target_switch: 'Target switch', team_eliminated: 'All defenders lost' };
export interface Marker { t: number; frame: number; agent: number | null; kind: string; label: string }
export function markers(r: Replay, assets: string[]): Marker[] {
  return r.events.map((e) => {
    const agent = e.intruder ?? e.drone ?? null;
    const who = agent == null ? '' : AGENTS[agent];
    const more = e.event === 'breach' && e.asset != null ? ` reached ${assets[e.asset]?.replaceAll('_', ' ')}` : e.reasons ? `: ${e.reasons.join(', ').replaceAll('_', ' ')}` : '';
    return { t: e.step * r.dt, frame: locate(r, e.step * r.dt)[0], agent, kind: e.event, label: `${EVENTS[e.event] ?? e.event}${who && `, ${who}`}${more}` };
  });
}
export function telemetryCsv(r: Replay) {
  const head = ['time_s', ...AGENTS.flatMap((_, i) => ['x', 'y', 'z', 'vx', 'vy', 'vz', 'active'].map((c) => `${agentCode(i)}_${c}`)), 'safety_interventions'];
  const rows = r.track.step.map((s, f) => [(s * r.dt).toFixed(2), ...AGENTS.flatMap((_, i) => [
    ...r.track.pos[f].slice(i * 3, i * 3 + 3), ...r.track.vel[f].slice(i * 3, i * 3 + 3)].map((v) => v / 100).concat(+aliveAt(r, f, i))), r.track.safety[f]]);
  return [head, ...rows].map((x) => x.join(',')).join('\n') + '\n';
}
