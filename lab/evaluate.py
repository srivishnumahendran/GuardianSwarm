"""Evaluate the exported lab policies two ways, and write the cross-language fixtures.

'argmax' always takes the likeliest action; 'sampled' draws from the policy's
distribution. The weights are the rounded JSON ones the browser runs.

    python -m lab.evaluate --workers 6
"""
import argparse
import json
import math
import multiprocessing as mp
import re
from pathlib import Path

import numpy as np

from .commons import Commons, Rng, scripted
from .train import AGENTS, EVAL_EPISODES, EVAL_START, evaluate


def forward(layers, x):
    x = np.asarray(x, float)
    for k, l in enumerate(layers):
        x = x @ np.asarray(l["w"]).T + np.asarray(l["b"])
        if k < len(layers) - 1:
            x = np.tanh(x)
    return x


def policy(layers, mode):
    layers = [dict(w=np.asarray(l["w"]), b=np.asarray(l["b"])) for l in layers]

    def act(env, obs, rng):
        z = forward(layers, obs)
        if mode == "argmax":
            return z.argmax(-1).tolist()
        p = np.exp(z - z.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        out = []
        for row in p:
            u, c, a = rng.random(), 0.0, 0
            for a, v in enumerate(row):  # the last action absorbs rounding
                c += v
                if u < c:
                    break
            out.append(a)
        return out
    return act


def job(path):
    method, seed = re.match(r"policy_(\w+)_(\d+)", path.stem).groups()
    act = policy(json.loads(path.read_text()), "sampled")
    result = path.with_name(f"result_{method}_{seed}.json")
    data = json.loads(result.read_text())
    data["evaluation_sampled"] = [evaluate(act, EVAL_START, EVAL_EPISODES, n) for n in (2, 3, 4, 6)]
    result.write_text(json.dumps(data))
    m = data["evaluation_sampled"][2]
    return f"{method} {seed}: sampled {m['collected']:.3f}, {m['steps']:.1f} steps, {m['collisions']:.1f} collisions"


def fixtures(folder, out):
    """Trajectories that the TypeScript port must reproduce exactly."""
    episodes = []
    for name in ("random", "greedy", "coordinated"):
        for agents, seed in ((2, 11), (4, 12), (6, 4_000_000_001)):
            env, rng = Commons(agents), Rng(seed + 1)
            obs, steps = env.reset(seed), []
            first = obs
            while not env.done:
                actions = scripted(env, name, rng)
                obs, rewards, _ = env.step(actions)
                steps.append(dict(actions=actions, pos=env.pos, rewards=rewards, items=len(env.items)))
            episodes.append(dict(policy=name, agents=agents, seed=seed, first_obs=first, last_obs=obs,
                                 collisions=env.collisions, collected=env.collected, steps=steps))
    layers = json.loads((folder / "policy_ippo_1.json").read_text())
    x = Commons(AGENTS).reset(900_000)
    Path(out).write_text(json.dumps(dict(
        rng=[Rng(s).random() for s in (0, 1, 4294967295)], episodes=episodes,
        network=dict(obs=x, logits=forward(layers, x).tolist())), separators=(",", ":")))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", default="results/lab")
    p.add_argument("--fixtures", default="web/src/lab/fixtures.json")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    folder = Path(a.dir)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for line in pool.imap_unordered(job, sorted(folder.glob("policy_*.json"))):
            print(line, flush=True)
    fixtures(folder, a.fixtures)


if __name__ == "__main__":
    main()
