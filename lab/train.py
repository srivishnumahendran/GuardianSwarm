"""Train small policies for the Commons environment under a strict budget.

One job = one (method, seed). Methods:
  ippo    shared actor, critic sees one agent's local observation
  mappo   shared actor, critic sees every agent's observation (training only)
  bc      behavioural cloning of the scripted 'coordinated' teacher
  dagger  bc, then roll out the student and let the teacher relabel its states

    python -m lab.train --workers 8          # every job, in parallel
"""
import argparse
import json
import multiprocessing as mp
import statistics
import time
from pathlib import Path

import numpy as np

from .commons import Commons, ITEMS, OBS_DIM, Rng, scripted

AGENTS, ENVS, ROLLOUT = 4, 16, 64
STEPS = 250_000          # environment steps per RL run (x4 agent decisions)
HIDDEN = 48
EVAL_START, EVAL_EPISODES = 900_000, 100   # never used for training
CURVE_START, CURVE_EPISODES = 800_000, 20  # used for learning curves only
HYPER = dict(lr=7e-4, gamma=0.97, gae_lambda=0.95, clip=0.2, epochs=4, minibatch=1024,
             entropy_coef=0.01, value_coef=0.5, hidden=HIDDEN, envs=ENVS, rollout=ROLLOUT)


def nets(central):
    import torch
    from torch import nn

    def mlp(i, o, gain):
        m = nn.Sequential(nn.Linear(i, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, o))
        for layer in m[::2]:
            nn.init.orthogonal_(layer.weight, 2 ** .5)
            nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(m[-1].weight, gain)
        return m
    torch.set_num_threads(1)
    return mlp(OBS_DIM, 5, .01), mlp(OBS_DIM * AGENTS + AGENTS if central else OBS_DIM, 1, 1.)


def greedy_net(actor):
    import torch

    def act(env, obs, _):
        with torch.no_grad():
            return actor(torch.tensor(obs)).argmax(-1).tolist()
    return act


def evaluate(act, start, episodes, agents=AGENTS):
    rows = []
    for k in range(episodes):
        env = Commons(agents)
        obs, rng = env.reset(start + k), Rng(start + k + 5_000_000)
        while not env.done:
            obs, _, _ = env.step(act(env, obs, rng))
        rows.append((sum(env.collected) / ITEMS, env.t, env.collisions, float(not env.items)))
    c = [r[0] for r in rows]
    return dict(collected=statistics.fmean(c), steps=statistics.fmean(r[1] for r in rows),
                collisions=statistics.fmean(r[2] for r in rows), cleared=statistics.fmean(r[3] for r in rows),
                collected_sd=statistics.stdev(c), episodes=episodes, agents=agents)


def train_rl(method, seed):
    import torch
    from torch.nn import functional as F
    torch.manual_seed(seed)
    central = method == "mappo"
    actor, critic = nets(central)
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=HYPER["lr"], eps=1e-5)
    envs = [Commons(AGENTS) for _ in range(ENVS)]
    next_seed = seed * 10_000 + 1
    obs = []
    for e in envs:
        obs.append(e.reset(next_seed))
        next_seed += 1
    eye = torch.eye(AGENTS).expand(ENVS, AGENTS, AGENTS)

    def critic_in(x):  # x: [..., AGENTS, OBS]
        if not central:
            return x
        joint = x.flatten(-2).unsqueeze(-2).expand(*x.shape[:-1], OBS_DIM * AGENTS)
        return torch.cat((joint, eye.expand(*x.shape[:-1], AGENTS)), -1)

    curve, steps, start = [], 0, time.monotonic()
    curve.append(dict(step=0, **evaluate(greedy_net(actor), CURVE_START, CURVE_EPISODES)))
    updates = STEPS // (ENVS * ROLLOUT)
    for u in range(updates):
        for g in opt.param_groups:
            g["lr"] = HYPER["lr"] * (1 - u / updates)
        X, A, L, V, R, D = [], [], [], [], [], []
        for _ in range(ROLLOUT):
            x = torch.tensor(obs)
            with torch.no_grad():
                dist = torch.distributions.Categorical(logits=actor(x))
                a = dist.sample()
                X.append(x); A.append(a); L.append(dist.log_prob(a)); V.append(critic(critic_in(x)).squeeze(-1))
            rewards, dones, obs = [], [], []
            for e, act in zip(envs, a.tolist()):
                o, r, d = e.step(act)
                if d:
                    # A cleared grid is terminal; the step limit is treated the same way
                    # because elapsed time is part of the observation.
                    o = e.reset(next_seed)
                    next_seed += 1
                rewards.append(r); dones.append(float(d)); obs.append(o)
            R.append(torch.tensor(rewards)); D.append(torch.tensor(dones).unsqueeze(-1))
        with torch.no_grad():
            nxt = critic(critic_in(torch.tensor(obs))).squeeze(-1)
        adv, carry = [None] * ROLLOUT, 0.
        for t in reversed(range(ROLLOUT)):
            delta = R[t] + HYPER["gamma"] * nxt * (1 - D[t]) - V[t]
            carry = delta + HYPER["gamma"] * HYPER["gae_lambda"] * (1 - D[t]) * carry
            adv[t], nxt = carry, V[t]
        adv, V = torch.stack(adv), torch.stack(V)
        ret = (adv + V).flatten()
        X = torch.stack(X); C = critic_in(X).flatten(0, 2); X = X.flatten(0, 2)
        A, L, adv = torch.stack(A).flatten(), torch.stack(L).flatten(), adv.flatten()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        stats = []
        for _ in range(HYPER["epochs"]):
            for idx in torch.randperm(len(A)).split(HYPER["minibatch"]):
                dist = torch.distributions.Categorical(logits=actor(X[idx]))
                ratio = (dist.log_prob(A[idx]) - L[idx]).exp()
                pol = -torch.minimum(ratio * adv[idx], ratio.clamp(1 - HYPER["clip"], 1 + HYPER["clip"]) * adv[idx]).mean()
                val = F.mse_loss(critic(C[idx]).squeeze(-1), ret[idx])
                ent = dist.entropy().mean()
                opt.zero_grad()
                (pol + HYPER["value_coef"] * val - HYPER["entropy_coef"] * ent).backward()
                torch.nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], .5)
                opt.step()
                stats.append((pol.item(), val.item(), ent.item()))
        steps += ENVS * ROLLOUT
        if (u + 1) % 12 == 0 or u == updates - 1:
            p, v, h = np.mean(stats, 0)
            curve.append(dict(step=steps, policy_loss=float(p), value_loss=float(v), entropy=float(h),
                              **evaluate(greedy_net(actor), CURVE_START, CURVE_EPISODES)))
    return actor, curve, dict(env_steps=steps, seconds=time.monotonic() - start)


def train_imitation(method, seed):
    import torch
    from torch.nn import functional as F
    torch.manual_seed(seed)
    actor, _ = nets(False)
    opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
    X, Y, curve, steps, start = [], [], [], 0, time.monotonic()
    rounds, per_round = 6, 40  # both methods see the same number of labelled episodes
    curve.append(dict(step=0, **evaluate(greedy_net(actor), CURVE_START, CURVE_EPISODES)))
    for r in range(rounds):
        student = greedy_net(actor)
        for k in range(per_round):
            env = Commons(AGENTS)
            s = seed * 10_000 + 1 + r * per_round + k
            obs, rng = env.reset(s), Rng(s + 7)
            while not env.done:
                label = scripted(env, "coordinated", rng)
                X.extend(obs); Y.extend(label)
                drive = student(env, obs, rng) if method == "dagger" and r > 0 else label
                obs, _, _ = env.step(drive)
                steps += 1
        x, y = torch.tensor(X), torch.tensor(Y)
        for _ in range(1200 // rounds * 2):
            idx = torch.randint(len(y), (512,))
            loss = F.cross_entropy(actor(x[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        curve.append(dict(step=steps, imitation_loss=loss.item(), labels=len(y),
                          **evaluate(greedy_net(actor), CURVE_START, CURVE_EPISODES)))
    return actor, curve, dict(env_steps=steps, seconds=time.monotonic() - start)


def job(spec):
    method, seed, out = spec
    if method in ("random", "greedy", "coordinated"):
        def act(env, obs, rng):
            return scripted(env, method, rng)
        curve, info = [], dict(env_steps=0, seconds=0.)
    else:
        actor, curve, info = (train_rl if method in ("ippo", "mappo") else train_imitation)(method, seed)
        act = greedy_net(actor)
        layers = [dict(w=[[round(v, 5) for v in row] for row in m.weight.tolist()],
                       b=[round(v, 5) for v in m.bias.tolist()]) for m in actor[::2]]
        (Path(out) / f"policy_{method}_{seed}.json").write_text(json.dumps(layers, separators=(",", ":")))
    result = dict(method=method, seed=seed, curve=curve, **info,
                  evaluation=[evaluate(act, EVAL_START, EVAL_EPISODES, n) for n in (2, 3, 4, 6)])
    (Path(out) / f"result_{method}_{seed}.json").write_text(json.dumps(result))
    m = result["evaluation"][2]
    print(f"{method:12s} seed {seed}: collected {m['collected']:.3f} steps {m['steps']:.1f} "
          f"collisions {m['collisions']:.1f} ({info['seconds']:.0f}s)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--methods", nargs="+", default=["ippo", "mappo", "bc", "dagger", "random", "greedy", "coordinated"])
    p.add_argument("--out", default="results/lab")
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "hyper.json").write_text(json.dumps(dict(HYPER, env_steps=STEPS, agents=AGENTS)))
    jobs = [(m, s, a.out) for m in a.methods for s in (a.seeds if m in ("ippo", "mappo", "bc", "dagger") else [0])]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for _ in pool.imap_unordered(job, jobs):
            pass


if __name__ == "__main__":
    main()
