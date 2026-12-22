"""Re-run recorded evaluations with the packaged weights and compare episode by episode.

Two kinds of record exist: archived per-episode results (seeds 69001+) for the 12k IPPO and
MANSAC policies, and the validation score that selected each checkpoint (seeds 20000+).

    python -m pipeline.reproduce --workers 6
"""
import argparse
import json
import multiprocessing as mp
import statistics
from pathlib import Path

from .rollouts import ROOT, load, rollout


def one(spec):
    policy_id, seed = spec
    policy, config, _ = load(policy_id)
    m, _ = rollout(config, policy, seed, False)
    return policy_id, seed, int(m["interceptions"]), float(m["weighted_protection_score"]), int(m["safety_interventions"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--archived", type=int, default=8, help="archived episodes per policy")
    p.add_argument("--out", default="results/reproduction.json")
    a = p.parse_args()
    archived = {}
    for policy, name in (("ippo_v3_dagger_warmstart_12k_best", "optiona_ippo_s69001_n30"),
                         ("mansac_v3_dagger_warmstart_12k_best", "optiona_mansac_s69001_n30")):
        for e in json.loads((ROOT / f"archive/evaluations/{name}.json").read_text())["episodes_detail"][:a.archived]:
            archived[policy, e["seed"]] = (e["interceptions"], e["weighted_protection"], e["safety_interventions"])
    validation = {"ippo_v1_independent_250k_best": 10, "mappo_v1_shared_individual_250k_best": 10}
    jobs = [*archived, *((policy, 20000 + k) for policy, n in validation.items() for k in range(n))]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        got = {(r[0], r[1]): r[2:] for r in pool.imap_unordered(one, jobs)}
    index = {e["file"][:-3]: e["best"] for e in json.loads((ROOT / "checkpoints/INDEX.json").read_text())}
    episodes = [dict(policy=k[0], seed=k[1], recorded=v, reproduced=got[k],
                     match=bool(v[0] == got[k][0] and abs(v[1] - got[k][1]) < 1e-9)) for k, v in archived.items()]
    scores = [dict(policy=p, episodes=n, recorded=index[p],
                   reproduced=statistics.fmean(got[p, 20000 + k][1] for k in range(n))) for p, n in validation.items()]
    Path(a.out).write_text(json.dumps(dict(episodes=episodes, validation=scores), indent=1))
    for e in episodes:
        print("match" if e["match"] else "DIFF ", e["policy"], e["seed"], e["recorded"], e["reproduced"])
    for s in scores:
        print(s)


if __name__ == "__main__":
    main()
