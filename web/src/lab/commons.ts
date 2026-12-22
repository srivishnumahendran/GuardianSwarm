/** Line-for-line port of lab/commons.py. commons.test.ts checks both against shared fixtures. */
export const SIZE = 10, ITEMS = 12, MAX_STEPS = 60, OBS_DIM = 23;
export const MOVES = [[0, 0], [0, -1], [0, 1], [1, 0], [-1, 0]] as const;
export type Point = readonly [number, number];
const same = (a: Point, b: Point) => a[0] === b[0] && a[1] === b[1];
const inside = (x: number, y: number) => x >= 0 && x < SIZE && y >= 0 && y < SIZE;

export class Rng {
  private state: number;
  constructor(seed: number) { this.state = seed >>> 0; }
  random() {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let t = this.state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  below(n: number) { return Math.floor(this.random() * n); }
}

export class Commons {
  pos: Point[] = []; items: Point[] = []; collected: number[] = []; blocked: boolean[] = []; collisions = 0; t = 0;
  constructor(readonly n = 4, readonly share = 0.5, readonly stepCost = 0.01, readonly collisionCost = 0.1) {
    if (!(n >= 2 && n <= 6)) throw new RangeError('agents must be between 2 and 6');
  }
  reset(seed: number) {
    const rng = new Rng(seed);
    const cells = Array.from({ length: SIZE * SIZE }, (_, i) => i);
    for (let i = 0; i < this.n + ITEMS; i++) {
      const j = i + rng.below(cells.length - i);
      [cells[i], cells[j]] = [cells[j], cells[i]];
    }
    const at = (c: number): Point => [c % SIZE, Math.floor(c / SIZE)];
    this.pos = cells.slice(0, this.n).map(at);
    this.items = cells.slice(this.n, this.n + ITEMS).map(at);
    this.collected = Array(this.n).fill(0);
    this.blocked = Array(this.n).fill(false);
    this.collisions = 0;
    this.t = 0;
    return this.observe();
  }
  get done() { return this.items.length === 0 || this.t >= MAX_STEPS; }

  step(actions: number[]) {
    const { n, pos } = this;
    const blocked: boolean[] = Array(n).fill(false);
    const want = actions.map((a, i): Point => {
      const x = pos[i][0] + MOVES[a][0], y = pos[i][1] + MOVES[a][1];
      return inside(x, y) ? [x, y] : pos[i];
    });
    for (let changed = true; changed;) {
      changed = false;
      for (let i = 0; i < n; i++) {
        if (same(want[i], pos[i])) continue;
        for (let j = 0; j < n; j++)
          if (i !== j && (same(want[i], want[j]) || (same(want[i], pos[j]) && same(want[j], pos[i])))) blocked[i] = true;
      }
      for (let i = 0; i < n; i++) if (blocked[i] && !same(want[i], pos[i])) { want[i] = pos[i]; changed = true; }
    }
    this.pos = want;
    this.blocked = blocked;
    const gain = want.map((p, i) => {
      const k = this.items.findIndex((q) => same(p, q));
      if (k < 0) return 0;
      this.items.splice(k, 1);
      this.collected[i]++;
      return 1;
    });
    this.collisions += blocked.filter(Boolean).length;
    this.t++;
    const mean = gain.reduce<number>((a, b) => a + b, 0) / n;
    const rewards = gain.map((g, i) => (1 - this.share) * g + this.share * mean - this.stepCost - (blocked[i] ? this.collisionCost : 0));
    return { obs: this.observe(), rewards, done: this.done };
  }

  nearest(i: number, points: Point[]) {
    const [x, y] = this.pos[i];
    return points.map((p, k) => [Math.abs(p[0] - x) + Math.abs(p[1] - y), k] as const)
      .sort((a, b) => a[0] - b[0] || a[1] - b[1]).map(([, k]) => points[k]);
  }

  observe() {
    return this.pos.map(([x, y], i) => {
      const mates = this.pos.filter((_, j) => j !== i);
      const items = this.nearest(i, this.items).slice(0, 3), near = this.nearest(i, mates).slice(0, 2);
      const o: number[] = [];
      for (let k = 0; k < 3; k++) o.push(...(items[k] ? [(items[k][0] - x) / 9, (items[k][1] - y) / 9, 1] : [0, 0, 0]));
      for (let k = 0; k < 2; k++) o.push(...(near[k] ? [(near[k][0] - x) / 9, (near[k][1] - y) / 9, 1] : [0, 0, 0]));
      for (let k = 0; k < 2; k++) {
        const it = items[k];
        const mine = it ? Math.abs(it[0] - x) + Math.abs(it[1] - y) : 0;
        o.push(it && mates.some((m) => Math.abs(it[0] - m[0]) + Math.abs(it[1] - m[1]) < mine) ? 1 : 0);
      }
      for (const [dx, dy] of MOVES.slice(1)) {
        const c: Point = [x + dx, y + dy];
        o.push(!inside(c[0], c[1]) || mates.some((m) => same(m, c)) ? 1 : 0);
      }
      o.push(this.items.length / ITEMS, this.t / MAX_STEPS);
      return o;
    });
  }
}

function toward(env: Commons, i: number, target: Point, rng: Rng) {
  const [x, y] = env.pos[i];
  const dx = target[0] - x, dy = target[1] - y;
  const h = dx ? (dx > 0 ? 3 : 4) : 0, v = dy ? (dy > 0 ? 2 : 1) : 0;
  for (const a of (Math.abs(dx) >= Math.abs(dy) ? [h, v] : [v, h]).filter(Boolean)) {
    const c: Point = [x + MOVES[a][0], y + MOVES[a][1]];
    if (!env.pos.some((p, j) => j !== i && same(p, c))) return a;
  }
  return rng.below(5);
}

export type Scripted = 'random' | 'greedy' | 'coordinated';
export function scripted(env: Commons, name: Scripted, rng: Rng): number[] {
  if (name === 'random') return env.pos.map(() => rng.below(5));
  if (!env.items.length) return env.pos.map(() => 0);
  if (name === 'greedy') return env.pos.map((_, i) => toward(env, i, env.nearest(i, env.items)[0], rng));
  const pairs = env.pos.flatMap((p, i) => env.items.map((q, k) => [Math.abs(p[0] - q[0]) + Math.abs(p[1] - q[1]), i, k] as const))
    .sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
  const claim = new Map<number, number>(), used = new Set<number>();
  for (const [, i, k] of pairs) if (!claim.has(i) && !used.has(k)) { claim.set(i, k); used.add(k); }
  return env.pos.map((_, i) => (claim.has(i) ? toward(env, i, env.items[claim.get(i)!], rng) : 0));
}

export type Layer = { w: number[][]; b: number[] };
/** Two tanh layers and a linear output, exactly as trained in lab/train.py. */
export function logits(layers: Layer[], input: number[]) {
  return layers.reduce((x, { w, b }, l) => w.map((row, i) => {
    let s = b[i];
    for (let j = 0; j < row.length; j++) s += row[j] * x[j];
    return l < layers.length - 1 ? Math.tanh(s) : s;
  }), input);
}
export const argmax = (v: number[]) => v.reduce((best, x, i) => (x > v[best] ? i : best), 0);
export function softmax(v: number[], temperature = 1) {
  const m = Math.max(...v), e = v.map((x) => Math.exp((x - m) / temperature)), s = e.reduce((a, b) => a + b);
  return e.map((x) => x / s);
}
