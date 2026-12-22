"""Commons: a small, neutral cooperative-collection environment.

A team of agents shares a grid and collects scattered items. It exists to teach
multi-agent RL ideas and is unrelated to the quadrotor research environment.
The browser runs a line-for-line TypeScript port (web/src/lab/commons.ts);
tests/fixtures keeps the two implementations identical.
"""
SIZE = 10
ITEMS = 12
MAX_STEPS = 60
OBS_DIM = 23
MOVES = ((0, 0), (0, -1), (0, 1), (1, 0), (-1, 0))  # stay, up, down, right, left
MASK = 0xFFFFFFFF


class Rng:
    """mulberry32, chosen because it is trivially portable to JavaScript."""

    def __init__(self, seed):
        self.state = seed & MASK

    def random(self):
        self.state = (self.state + 0x6D2B79F5) & MASK
        t = self.state
        t = ((t ^ (t >> 15)) * (t | 1)) & MASK
        t ^= (t + ((t ^ (t >> 7)) * (t | 61) & MASK)) & MASK
        return ((t ^ (t >> 14)) & MASK) / 4294967296

    def below(self, n):
        return int(self.random() * n)


class Commons:
    def __init__(self, agents=4, share=0.5, step_cost=0.01, collision_cost=0.1):
        if not 2 <= agents <= 6:
            raise ValueError("agents must be between 2 and 6")
        self.n, self.share = agents, share
        self.step_cost, self.collision_cost = step_cost, collision_cost

    def reset(self, seed):
        rng = Rng(seed)
        cells = list(range(SIZE * SIZE))
        for i in range(self.n + ITEMS):  # partial Fisher-Yates
            j = i + rng.below(len(cells) - i)
            cells[i], cells[j] = cells[j], cells[i]
        self.pos = [(c % SIZE, c // SIZE) for c in cells[:self.n]]
        self.items = [(c % SIZE, c // SIZE) for c in cells[self.n:self.n + ITEMS]]
        self.collected = [0] * self.n
        self.collisions = 0
        self.t = 0
        return self.observe()

    @property
    def done(self):
        return not self.items or self.t >= MAX_STEPS

    def step(self, actions):
        want = []
        blocked = [False] * self.n
        for i, a in enumerate(actions):
            x, y = self.pos[i][0] + MOVES[a][0], self.pos[i][1] + MOVES[a][1]
            if not (0 <= x < SIZE and 0 <= y < SIZE):
                x, y = self.pos[i]
            want.append((x, y))
        # Agents that contest a cell all stay put; repeat because a stayer can block others.
        changed = True
        while changed:
            changed = False
            for i in range(self.n):
                if want[i] == self.pos[i]:
                    continue
                for j in range(self.n):
                    if i != j and (want[i] == want[j]
                                   or (want[i] == self.pos[j] and want[j] == self.pos[i])):
                        blocked[i] = True
            for i in range(self.n):
                if blocked[i] and want[i] != self.pos[i]:
                    want[i] = self.pos[i]
                    changed = True
        self.pos = want
        gain = [0.0] * self.n
        for i, p in enumerate(self.pos):
            if p in self.items:
                self.items.remove(p)
                self.collected[i] += 1
                gain[i] = 1.0
        self.collisions += sum(blocked)
        self.t += 1
        mean = sum(gain) / self.n
        rewards = [(1 - self.share) * gain[i] + self.share * mean - self.step_cost
                   - (self.collision_cost if blocked[i] else 0.0) for i in range(self.n)]
        return self.observe(), rewards, self.done

    def nearest(self, i, points):
        x, y = self.pos[i]
        order = sorted(range(len(points)), key=lambda k: (abs(points[k][0] - x) + abs(points[k][1] - y), k))
        return [points[k] for k in order]

    def observe(self):
        out = []
        for i in range(self.n):
            x, y = self.pos[i]
            mates = [p for j, p in enumerate(self.pos) if j != i]
            items = self.nearest(i, self.items)[:3]
            near = self.nearest(i, mates)[:2]
            o = []
            for k in range(3):
                o += [(items[k][0] - x) / 9, (items[k][1] - y) / 9, 1.0] if k < len(items) else [0.0] * 3
            for k in range(2):
                o += [(near[k][0] - x) / 9, (near[k][1] - y) / 9, 1.0] if k < len(near) else [0.0] * 3
            for k in range(2):  # is a teammate strictly closer to this item than I am?
                if k < len(items):
                    ix, iy = items[k]
                    mine = abs(ix - x) + abs(iy - y)
                    o.append(1.0 if any(abs(ix - mx) + abs(iy - my) < mine for mx, my in mates) else 0.0)
                else:
                    o.append(0.0)
            for dx, dy in MOVES[1:]:
                c = (x + dx, y + dy)
                o.append(1.0 if not (0 <= c[0] < SIZE and 0 <= c[1] < SIZE) or c in mates else 0.0)
            o += [len(self.items) / ITEMS, self.t / MAX_STEPS]
            out.append(o)
        return out


def toward(env, i, target, rng):
    """One step toward target: try the longer axis first, sidestep if a teammate is there."""
    x, y = env.pos[i]
    dx, dy = target[0] - x, target[1] - y
    horizontal = (3 if dx > 0 else 4) if dx else None
    vertical = (2 if dy > 0 else 1) if dy else None
    options = [a for a in ((horizontal, vertical) if abs(dx) >= abs(dy) else (vertical, horizontal)) if a]
    mates = [p for j, p in enumerate(env.pos) if j != i]
    for a in options:
        if (x + MOVES[a][0], y + MOVES[a][1]) not in mates:
            return a
    return rng.below(5)


def scripted(env, name, rng):
    """random | greedy (everyone chases the nearest item) | coordinated (claims are unique)."""
    if name == "random":
        return [rng.below(5) for _ in range(env.n)]
    if not env.items:
        return [0] * env.n
    if name == "greedy":
        return [toward(env, i, env.nearest(i, env.items)[0], rng) for i in range(env.n)]
    pairs = sorted((abs(x - ix) + abs(y - iy), i, k) for i, (x, y) in enumerate(env.pos)
                   for k, (ix, iy) in enumerate(env.items))
    claim, used = {}, set()
    for _, i, k in pairs:
        if i not in claim and k not in used:
            claim[i] = k
            used.add(k)
    return [toward(env, i, env.items[claim[i]], rng) if i in claim else 0 for i in range(env.n)]
