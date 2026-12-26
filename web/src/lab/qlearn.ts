/** Independent tabular Q-learning with one shared table: small enough to learn live in a browser tab. */
import { argmax, Commons, ITEMS, Rng } from './commons';

export interface Settings { seed: number; agents: number; share: number; collisionCost: number; epsilon: number; alpha: number; gamma: number; episodes: number }
export const DEFAULTS: Settings = { seed: 1, agents: 3, share: 0, collisionCost: 0.1, epsilon: 0.3, alpha: 0.2, gamma: 0.9, episodes: 3000 };
export const MAX_EPISODES = 6000;
const STATES = 25 * 9 * 2 * 16;

const bin5 = (v: number) => (v === 0 ? 2 : v * 9 <= -2 ? 0 : v < 0 ? 1 : v * 9 >= 2 ? 4 : 3);
/** Direction of the nearest item, direction of the nearest teammate, whether that teammate is closer, blocked sides. */
export function stateOf(o: number[]) {
  const item = o[2] ? bin5(o[0]) * 5 + bin5(o[1]) : 12;
  const mate = (Math.sign(o[9]) + 1) * 3 + Math.sign(o[10]) + 1;
  const walls = o[17] + 2 * o[18] + 4 * o[19] + 8 * o[20];
  return ((item * 9 + mate) * 2 + o[15]) * 16 + walls;
}

export class QLearner {
  q: Float32Array = new Float32Array(STATES * 5);
  visited = new Uint8Array(STATES);
  episode = 0;
  private rng: Rng;
  constructor(readonly s: Settings) { this.rng = new Rng(s.seed + 77); }
  row(state: number) { return Array.from(this.q.subarray(state * 5, state * 5 + 5)); }
  best(state: number, rng = this.rng) {
    const r = this.row(state), m = Math.max(...r);
    const ties = r.flatMap((v, i) => (v === m ? [i] : []));
    return ties[ties.length > 1 ? rng.below(ties.length) : 0];
  }
  /** Exploration decays linearly to 0.02 over the first 80% of training. */
  epsilon() { return Math.max(0.02, this.s.epsilon * (1 - this.episode / (0.8 * this.s.episodes))); }
  trainEpisode() {
    const { agents, share, collisionCost, alpha, gamma, seed } = this.s;
    const env = new Commons(agents, share, 0.01, collisionCost);
    let states = env.reset(seed * 100_000 + this.episode).map(stateOf);
    const eps = this.epsilon();
    while (!env.done) {
      const actions = states.map((s) => (this.rng.random() < eps ? this.rng.below(5) : this.best(s)));
      const { obs, rewards } = env.step(actions);
      const next = obs.map(stateOf), cleared = env.items.length === 0;
      states.forEach((s, i) => {
        const k = s * 5 + actions[i];
        const target = rewards[i] + (cleared ? 0 : gamma * Math.max(...this.row(next[i])));
        this.q[k] += alpha * (target - this.q[k]);
        this.visited[s] = 1;
      });
      states = next;
    }
    this.episode++;
  }
  /** Greedy evaluation on seeds that training never uses. */
  evaluate(episodes = 20) {
    let collected = 0, steps = 0, collisions = 0;
    for (let k = 0; k < episodes; k++) {
      const env = new Commons(this.s.agents), rng = new Rng(k + 5);
      let obs = env.reset(4_000_000_000 + k);
      while (!env.done) obs = env.step(obs.map((o) => this.best(stateOf(o), rng))).obs;
      collected += (ITEMS - env.items.length) / ITEMS; steps += env.t; collisions += env.collisions;
    }
    return { episode: this.episode, collected: collected / episodes, steps: steps / episodes, collisions: collisions / episodes, epsilon: this.epsilon(), states: this.visited.reduce((a, b) => a + b, 0) };
  }
}
export type Progress = ReturnType<QLearner['evaluate']>;
export { argmax };
