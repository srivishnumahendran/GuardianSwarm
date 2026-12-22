import { describe, expect, it } from 'vitest';
import { argmax, Commons, logits, Rng, scripted, softmax, type Scripted } from './commons';
import fixtures from './fixtures.json';
import { DEFAULTS, QLearner, stateOf } from './qlearn';

describe('port of the Python lab environment', () => {
  it('draws the same random numbers', () => {
    expect([0, 1, 4294967295].map((s) => new Rng(s).random())).toEqual(fixtures.rng);
  });

  it.each(fixtures.episodes.map((e) => [`${e.policy}, ${e.agents} agents, seed ${e.seed}`, e] as const))('replays %s step for step', (_, e) => {
    const env = new Commons(e.agents), rng = new Rng(e.seed + 1);
    let obs = env.reset(e.seed);
    const near = (a: number[][], b: number[][]) => a.forEach((r, i) => r.forEach((v, k) => expect(v).toBeCloseTo(b[i][k], 12)));
    near(obs, e.first_obs);
    for (const s of e.steps) {
      const actions = scripted(env, e.policy as Scripted, rng);
      expect(actions).toEqual(s.actions);
      const out = env.step(actions);
      obs = out.obs;
      expect(env.pos).toEqual(s.pos);
      expect(env.items).toHaveLength(s.items);
      out.rewards.forEach((r, i) => expect(r).toBeCloseTo(s.rewards[i], 12));
    }
    expect(env.done).toBe(true);
    near(obs, e.last_obs);
    expect([env.collisions, env.collected]).toEqual([e.collisions, e.collected]);
  });

  it('refuses team sizes the environment does not support', () => {
    for (const n of [0, 1, 7, NaN]) expect(() => new Commons(n)).toThrow(RangeError);
  });
});

describe('network helpers', () => {
  it('applies tanh between layers but not on the output', () => {
    const layers = [{ w: [[1, 0], [0, 2]], b: [0, 1] }, { w: [[3, 1]], b: [0.5] }];
    expect(logits(layers, [0.2, -0.4])[0]).toBeCloseTo(3 * Math.tanh(0.2) + Math.tanh(0.2) + 0.5, 12);
  });
  it('gives stable probabilities for large logits', () => {
    const p = softmax([1000, 999, -1000]);
    expect(p.reduce((a, b) => a + b)).toBeCloseTo(1);
    expect(argmax(p)).toBe(0);
  });
});

describe('browser Q-learning', () => {
  it('is deterministic and improves on unseen layouts', () => {
    const run = () => { const q = new QLearner({ ...DEFAULTS, episodes: 1200 }); const before = q.evaluate(); for (let i = 0; i < 1200; i++) q.trainEpisode(); return [before, q.evaluate()]; };
    const [before, after] = run();
    expect(after.collected).toBeGreaterThan(before.collected + 0.15);
    expect(run()[1]).toEqual(after);
  });
  it('keeps every state inside the table', () => {
    const q = new QLearner(DEFAULTS), rng = new Rng(3);
    for (let e = 0; e < 40; e++) {
      const env = new Commons(2 + (e % 5));
      let obs = env.reset(e);
      while (!env.done) { obs.forEach((o) => { const s = stateOf(o); expect(Number.isInteger(s) && s >= 0 && s < q.visited.length).toBe(true); }); obs = env.step(env.pos.map(() => rng.below(5))).obs; }
    }
  });
});
