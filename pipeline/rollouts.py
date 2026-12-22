"""Run the packaged policies in the original simulator and record what happens.

Produces two things from the *unmodified* checkpoints and simulator source:

* held-out evaluation rows (one per policy, scenario and episode seed), and
* telemetry replays for the first predetermined seed(s) of each scenario.

Replays always use the first seeds of the held-out range, never hand-picked
episodes. Work is sharded over processes; each shard is resumable because
finished episodes are skipped.

    python -m pipeline.rollouts --episodes 15 --workers 5
"""
import argparse
import gzip
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# One trained condition, one degraded-sensing condition and two never seen in training.
SCENARIO_NAMES = ["standard", "fog", "unseen_spawns", "evasive"]
BASELINES = ["pursuit", "random", "hover"]
SEED_START = 10000
STRIDE = 2  # record at 10 Hz; decisions run at 20 Hz


def policy_ids():
    from swarm.checkpoints import ENTRIES
    return [e.file[:-3] for e in ENTRIES] + BASELINES


def load(policy_id):
    """Return (policy, env config, metadata). Hashes are checked before unpickling."""
    from swarm.config import load_config
    if policy_id in BASELINES:
        # evaluate.py gives baselines a default config without the safety filter;
        # here they share the learned policies' environment so outcomes are comparable.
        return policy_id, load_config(ROOT / "configs/main.yaml")["env"], None
    from swarm.checkpoints import CHECKPOINT_DIR
    from swarm.evaluation import load_policy, sha256_file
    path = CHECKPOINT_DIR / f"{policy_id}.pt"
    index = {e["file"]: e for e in json.loads((CHECKPOINT_DIR / "INDEX.json").read_text())}
    digest = sha256_file(path)
    if digest != index[path.name]["packaged_sha256"]:
        raise RuntimeError(f"Checksum mismatch: {path.name}")
    from .pickle_scan import check
    check(path)  # no code-executing imports in the pickle
    policy, saved = load_policy(path)
    if not saved["compatibility"]["ok"]:
        raise RuntimeError(f"{path.name}: {saved['compatibility']['blocking']}")
    return policy, saved["config"]["env"], digest


def rollout(config, policy, seed, record):
    """Same loop as swarm.evaluation.run_episode, plus per-step telemetry."""
    from swarm.env import GuardianSwarmEnv
    from swarm.evaluation import baseline_actions
    env = GuardianSwarmEnv(config)
    try:
        obs, _ = env.reset(seed=int(seed))
        rng = np.random.default_rng(seed + 987654)
        total = np.zeros(3)
        held = env.positions.copy()
        track = dict(step=[], pos=[], vel=[], alive=[], ret=[], nearest=[], safety=[], wind=[])

        def snap():
            for i in range(6):
                if env.alive[i]:
                    held[i] = env.positions[i]
            active = [i for i in range(3) if env.alive[i]]
            track["step"].append(env.step_count)
            track["pos"].append([int(round(v * 100)) for v in held.ravel()])
            track["vel"].append([int(round(v * 100)) if env.alive[i] else 0
                                 for i in range(6) for v in env.velocities[i]])
            track["alive"].append(int(sum(1 << i for i in range(6) if env.alive[i])))
            track["ret"].append([round(float(v), 3) for v in total])
            track["nearest"].append([
                round(min(float(np.linalg.norm(env.positions[k] - env.positions[j])) for k in active), 2)
                if env.alive[j] and active else None for j in (3, 4, 5)])
            track["safety"].append(int(env.metrics["safety_interventions"]))
            track["wind"].append([round(float(v), 2) for v in env._wind()[:2]])

        if record:
            snap()
        while env.agents:
            x = np.stack([obs[a] for a in env.possible_agents])
            action = (baseline_actions(x, policy, rng, config) if isinstance(policy, str)
                      else policy.act(x[None], True)[0][0])
            action = action * (x[:, -1] > .5)[:, None]
            obs, reward, *_ = env.step(dict(zip(env.possible_agents, action)))
            total += np.array(list(reward.values()))
            if record and (env.step_count % STRIDE == 0 or not env.agents):
                snap()
        metrics = env.episode_metrics()
        metrics.update(episode_return=float(total.mean()), weather=env.weather)
        extra = dict(track=track, events=env.events, dt=env.dt, weather=env.weather,
                     status=env.status, targets=[int(t) for t in env.targets],
                     initial_targets=[int(t) for t in env.initial_targets],
                     asset_values=[int(v) for v in env.poi_values],
                     sensor_range=round(env.cfg.detection_range * env.sensor_multiplier, 2)) if record else None
        return metrics, extra
    finally:
        env.close()


def shard(args):
    policy_id, scenario, seeds, recorded, out = args
    import torch
    from swarm.config import SCENARIOS
    torch.set_num_threads(1)
    rows_file = Path(out) / "episodes" / f"{policy_id}__{scenario}__{seeds[0]}.jsonl"
    if rows_file.exists():
        return 0, 0.
    start = time.monotonic()
    policy, base, digest = load(policy_id)
    config = {**base, **SCENARIOS[scenario]}
    rows = []
    for seed in seeds:
        metrics, extra = rollout(config, policy, seed, seed in recorded)
        rows.append(dict(policy=policy_id, scenario=scenario, episode_seed=seed,
                         checkpoint_sha256=digest, **metrics))
        if extra:
            replay = dict(schema=3, id=f"{policy_id}__{scenario}__{seed}", policy=policy_id,
                          scenario=scenario, seed=seed, checkpoint_sha256=digest, stride=STRIDE,
                          config=config, metrics=metrics, **extra)
            path = Path(out) / "replays" / f"{replay['id']}.json.gz"
            path.write_bytes(gzip.compress(
                json.dumps(replay, separators=(",", ":"), allow_nan=False).encode(), 9, mtime=0))
    tmp = rows_file.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.rename(rows_file)
    return len(rows), time.monotonic() - start


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=int, default=15)
    p.add_argument("--policies", nargs="*", default=None)
    p.add_argument("--scenarios", nargs="*", default=SCENARIO_NAMES)
    p.add_argument("--record", type=int, default=1, help="replays per scenario (first seeds)")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    p.add_argument("--chunk", type=int, default=5)
    p.add_argument("--out", default="results/holdout_v2")
    a = p.parse_args()
    out = Path(a.out)
    for sub in ("episodes", "replays"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    jobs = []
    for first in range(0, a.episodes, a.chunk):
        seeds = list(range(SEED_START + first, SEED_START + min(first + a.chunk, a.episodes)))
        for policy in a.policies or policy_ids():
            for scenario in a.scenarios:
                n = a.record + (2 if scenario == "standard" else 0)
                jobs.append((policy, scenario, seeds, set(range(SEED_START, SEED_START + n)), str(out)))
    began, done = time.monotonic(), 0
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for k, (n, _) in enumerate(pool.imap_unordered(shard, jobs), 1):
            done += n
            if k % 10 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)} shards, {done} episodes, {time.monotonic() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main()
