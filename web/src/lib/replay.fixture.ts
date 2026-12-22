import type { Replay } from './types';

/** Tiny made-up replay for unit tests only. Five frames; the last one is 0.05 s after the fourth. */
export function demoReplay(): Replay {
  const step = [0, 2, 4, 6, 7], six = <T,>(f: (i: number) => T) => Array.from({ length: 6 }, (_, i) => f(i));
  return {
    id: 'demo', policy: 'pursuit', scenario: 'standard', seed: 10000, checkpoint_sha256: null, stride: 2, dt: 0.05, weather: 'clear', sensor_range: 65,
    asset_values: [1, 1, 1, 1, 1], status: [], config: {}, metrics: { weighted_protection_score: 0.4, defender_failures: 1, safety_interventions: 2, asset_protection_rate: 0.8 },
    events: [{ step: 3, event: 'interception', intruder: 0 }, { step: 6, event: 'breach', intruder: 1, asset: 0 }, { step: 7, event: 'flight_failure', drone: 3, reasons: ['out_of_bounds'] }],
    track: {
      step, pos: step.map((s) => six((i) => [s * 50 + i * 0, i * 1000, 3000]).flat()), vel: step.map(() => six(() => [1000, 0, 0]).flat()),
      alive: [63, 63, 62, 62, 54], ret: step.map((s) => [s, s, s]), nearest: step.map(() => [10, 20, 30]), safety: step.map(() => 0), wind: step.map(() => [0, 0]),
    },
  };
}
