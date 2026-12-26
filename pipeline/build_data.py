"""Turn research records into the read-only JSON the studio serves (stdlib only).

Inputs : runs/, archive/evaluations/, configs/, checkpoints/INDEX.json and the
         generated results/ (see pipeline.rollouts, pipeline.inspect_checkpoints, lab.train)
Output : data/studio/

Nothing is estimated or filled in: a metric that a run did not log is absent.
"""
import csv
import gzip
import hashlib
import io
import json
import math
import re
import shutil
import statistics
from collections import defaultdict
from pathlib import Path

from swarm.checkpoints import ENTRIES
from swarm.map_config import building_specification, poi_specification, road_specification

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/studio"
MAX_POINTS = 400
RUN_NAMES = {
    "runs/main/ippo/seed_11": ("ippo-250k", "IPPO, 250k curriculum"),
    "runs/main/mappo/seed_11": ("mappo-250k", "MAPPO shared actor, 250k curriculum"),
    "runs/main/mansac/seed_11": ("mansac-250k", "MANSAC, 250k curriculum"),
    "runs/optiona/ippo_dagger_12k_seed_11": ("ippo-dagger-12k", "IPPO, DAgger warm start, 12k"),
    "runs/optiona/mappo_shared_team_v4_12k_seed_81": ("mappo-team-12k", "MAPPO team critic, DAgger warm start, 12k"),
    "runs/optiona/mansac_dagger_12k_seed_11": ("mansac-dagger-12k", "MANSAC, DAgger warm start, 12k"),
}
EPISODE_COLUMNS = ["step", "training_stage", "episode_return", "episode_length", "interception_rate", "breach_rate",
                   "unresolved_rate", "intruder_failure_rate", "weighted_protection_score", "defender_failures",
                   "collisions", "safety_interventions", "coordination_efficiency"]
OUTCOMES = ["interception_rate", "breach_rate", "unresolved_rate", "intruder_failure_rate"]
EVAL_METRICS = OUTCOMES + ["weighted_protection_score", "asset_protection_rate", "defender_failures", "collisions",
                           "safety_interventions", "episode_length", "mean_interception_seconds",
                           "coordination_efficiency"]


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write(name, value):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False))


def write_csv(name, rows, columns):
    text = io.StringIO()
    w = csv.DictWriter(text, columns, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    path = OUT / "csv" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(text.getvalue().encode(), 9, mtime=0))


def sig(v, digits=6):
    return float(f"{v:.{digits}g}") if isinstance(v, float) else v


def buckets(rows, limit=MAX_POINTS):
    """Average consecutive log rows so that long runs stay readable; report the bucket size."""
    size = max(1, math.ceil(len(rows) / limit))
    if size == 1:
        return rows, 1
    result = []
    for i in range(0, len(rows), size):
        part = rows[i:i + size]
        row = {}
        for key in {k for r in part for k in r}:
            values = [r[key] for r in part if r.get(key) is not None]
            numeric = values and all(isinstance(v, (int, float)) for v in values)
            row[key] = (values[-1] if key in ("step", "updates", "elapsed_seconds") or not numeric
                        else statistics.fmean(values))
        result.append(row)
    return result, size


def columns(rows, names=None):
    names = names or sorted({k for r in rows for k in r})
    return {n: [sig(r.get(n)) for r in rows] for n in names if any(r.get(n) is not None for r in rows)}


def clean_config(config):
    """Reduce recorded absolute paths to file names; everything else is untouched."""
    return json.loads(re.sub(r'"(?:/[^"/]+)+/([^"/]+)"', r'"\1"', json.dumps(config)))


def interval(values):
    values = [v for v in values if v is not None]
    if not values:
        return dict(mean=None, half=None, n=0)
    n = len(values)
    # 95% normal-approximation half width over episodes.
    half = 1.96 * statistics.stdev(values) / math.sqrt(n) if n > 1 else None
    return dict(mean=sig(statistics.fmean(values)), half=sig(half) if half is not None else None, n=n)


def build_runs():
    index = []
    for rel, (run_id, title) in RUN_NAMES.items():
        folder = ROOT / rel
        config = clean_config(json.loads((folder / "config.json").read_text()))
        runtime = json.loads((folder / "runtime.json").read_text())
        status = json.loads((folder / "status.json").read_text())
        updates, episodes, validation = (read_jsonl(folder / f"{n}.jsonl") for n in ("updates", "episodes", "validation"))
        shown, bucket = buckets(updates)
        best = max(validation, key=lambda r: (r["weighted_protection_score"], r["step"]))  # train.py saves on >=, so a tie keeps the latest step
        summary = dict(
            id=run_id, title=title, algorithm=runtime["algorithm"], seed=runtime["seed"], status=status["status"],
            family="curriculum-250k" if "250k" in run_id else "warm-start-12k", source=rel,
            steps=status["step"], updates=updates[-1]["updates"], episodes=len(episodes),
            seconds=sig(updates[-1]["elapsed_seconds"]), best_validation=status["best_validation_score"],
            best_step=best["step"], validation_episodes=config["train"]["validation_episodes"],
            python=runtime["python"].split()[0], torch=runtime["torch"], gpu=runtime["gpu"],
            shaping_scale=config["env"]["shaping_scale"], curriculum=bool(config["train"]["curriculum"]),
            warm_start=bool(config["train"].get("teacher_bootstrap")))
        index.append(summary)
        write(f"runs/{run_id}.json", dict(summary=summary,
            config=config, bucket=bucket, updates=columns(shown),
            episodes_data=columns(episodes, EPISODE_COLUMNS), validation=columns(validation)))
        for table, rows in (("updates", updates), ("episodes", episodes), ("validation", validation)):
            names = list(dict.fromkeys(k for r in rows for k in r))
            write_csv(f"{run_id}.{table}.csv.gz", rows, names)
    write("runs.json", index)
    return {rel: run_id for rel, (run_id, _) in RUN_NAMES.items()}


def networks(row):
    """Group tensors into named networks: {name, copies, layers:[in, hidden, ..., out]}."""
    groups = defaultdict(list)
    for name, shape in row["tensors"].items():
        if len(shape) == 2 and name.endswith("weight"):
            groups[name.rsplit(".", 2)[0]].append(shape)
    result = {}
    for name, shapes in groups.items():
        layers = [shapes[0][1]] + [s[0] for s in shapes]
        base = re.sub(r"\.\d+(?=\.|$)", "", name)
        entry = result.setdefault((base, tuple(layers)), dict(name=base, copies=0, layers=layers))
        entry["copies"] += 1
    return list(result.values())


def build_models(run_ids):
    inspected = json.loads((ROOT / "results/checkpoints.json").read_text())
    index = {e["file"]: e for e in json.loads((ROOT / "checkpoints/INDEX.json").read_text())}
    entries = {e.file: e for e in ENTRIES}
    models = []
    for row in inspected:
        name = Path(row["file"]).name
        primary = row["file"].startswith("checkpoints/")
        entry = entries.get(name)
        model = dict(
            id=name[:-3], file=name, status="supported" if primary else "archived", algorithm=row["algorithm"],
            step=row["step"], seed=row["seed"], variant=row["variant"], bytes=row["bytes"], sha256=row["sha256"],
            parameters=row["parameters"], networks=networks(row), schema_version=row["schema_version"],
            observation_dim=86, action_dim=4)
        if primary:
            model.update(
                title=entry.title, recipe=entry.recipe, notes=entry.notes, version=entry.variation,
                best_validation=entry.best_validation, run=run_ids["runs/" + entry.source_run],
                selection=("Last training step" if "_final" in name else "Best validation weighted protection"),
                original_sha256=index[name]["original_sha256"],
                observation_signature=index[name]["observation_signature"])
        else:
            model.update(title=name[:-3].replace("_", " "), version=None, run=None, best_validation=None,
                         selection=None, notes=ARCHIVE_NOTES.get(name, ""), recipe="")
            if row["schema_version"] is None:
                model["notes"] += " Actor weights only; the evaluation loader does not open this format."
        models.append(model)
    seen = defaultdict(list)
    for m in models:
        seen[m["sha256"]].append(m["id"])
    for m in models:
        m["identical_to"] = [i for i in seen[m["sha256"]] if i != m["id"]]
    write("models.json", models)


ARCHIVE_NOTES = {
    "optiona_mappo_v4_12k_seed81_final_12288.pt": "Shared-team MAPPO, last training step.",
    "optiona_mappo_v4_12k_seed81_snapshot_6144.pt": "Shared-team MAPPO, step 6,144 snapshot.",
    "optiona_dagger_bootstrap_mappo_actor.pt": "DAgger actor used to warm-start shared-team MAPPO.",
    "optiona_dagger_round3_bootstrap_actor.pt": "DAgger round 3 actor used as a warm start.",
    "optiona_dagger_round3_best_actor.pt": "DAgger round 3 actor, selected.",
    "optiona_dagger_pilot_71_best_actor.pt": "DAgger pilot actor, selected.",
    "optiona_original_bc_actor.pt": "Behaviour-cloned actor before DAgger.",
    "v8_pursuit_teacher_actor_seed11.pt": "Actor cloned from the rule-based pursuit teacher.",
    "hierarchical_discrete_mappo_pilot_8192_seed41.pt": "Hierarchical discrete-action MAPPO pilot.",
    "hierarchical_discrete_mappo_coordination_8192_seed51.pt": "Hierarchical discrete-action MAPPO, coordination pilot.",
    "hybrid_v8_mappo_250k_final.pt": "Copy of the 250k MAPPO final weights kept with the hybrid evaluator.",
}


def build_evaluation():
    rows = []
    for path in sorted((ROOT / "results/holdout_v2/episodes").glob("*.jsonl")):
        rows += read_jsonl(path)
    rows.sort(key=lambda r: (r["policy"], r["scenario"], r["episode_seed"]))
    keys = [(r["policy"], r["scenario"], r["episode_seed"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise SystemExit("Duplicate evaluation episodes")
    groups = defaultdict(list)
    for r in rows:
        groups[r["policy"], r["scenario"]].append(r)
    if len({len(g) for g in groups.values()}) != 1:
        raise SystemExit("Evaluation is unbalanced; finish pipeline.rollouts first")
    cells = [dict(policy=p, scenario=s, metrics={m: interval([r[m] for r in g]) for m in EVAL_METRICS})
             for (p, s), g in groups.items()]
    history = []
    for path in sorted((ROOT / "archive/evaluations").glob("*.json")):
        d = json.loads(path.read_text())
        history.append(dict(id=path.stem, mode=d["mode"], episodes=d["episodes"], captures=d["captures"],
                            intruders=d["intruders"], rate=sig(d["rate"]), seed_start=d["seed_start"],
                            weighted_protection=sig(d["weighted_protection"]),
                            safety_per_episode=sig(d["safety_per_episode"]),
                            algorithm="mansac" if "mansac" in path.stem else "ippo",
                            family="warm-start-12k" if "optiona" in path.stem else "curriculum-250k"))
    write("evaluation.json", dict(
        episodes_per_cell=len(next(iter(groups.values()))), seed_start=min(r["episode_seed"] for r in rows),
        total_episodes=len(rows), policies=sorted({k[0] for k in groups}), scenarios=list(dict.fromkeys(
            s for s in ["standard", "fog", "gusty", "unseen_spawns", "weave", "target_switch", "evasive"]
            if any(k[1] == s for k in groups))), metrics=EVAL_METRICS, cells=cells, historical=history))
    write_csv("evaluation.csv.gz", rows, ["policy", "scenario", "episode_seed", "weather", *EVAL_METRICS,
                                          "episode_return", "checkpoint_sha256"])


def build_replays():
    target = OUT / "replays"
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    index = []
    for path in sorted((ROOT / "results/holdout_v2/replays").glob("*.json.gz")):
        r = json.loads(gzip.decompress(path.read_bytes()))
        shutil.copyfile(path, target / path.name)
        m = r["metrics"]
        index.append(dict(id=r["id"], policy=r["policy"], scenario=r["scenario"], seed=r["seed"], weather=r["weather"],
                          frames=len(r["track"]["step"]), seconds=sig(m["simulated_seconds"]),
                          bytes=path.stat().st_size, events=len(r["events"]),
                          **{k: sig(m[k]) for k in [*OUTCOMES, "weighted_protection_score", "defender_failures"]}))
    write("replays.json", index)


def build_environment():
    write("environment.json", dict(
        bounds=dict(x=80, y=80, z=[0.5, 50]), physics_hz=240, control_hz=120, decision_hz=20, max_seconds=35,
        capture_radius=3.0, target_radius=4.0,
        assets=[dict(s, colour=None) for s in poi_specification()],
        buildings=[dict(s, colour=None) for s in building_specification()],
        roads=[dict(s, colour=None) for s in road_specification()]))


def build_lab():
    folder = ROOT / "results/lab"
    results = [json.loads(p.read_text()) for p in sorted(folder.glob("result_*.json"))]
    for r in results:
        r["curve"] = [{k: sig(v, 4) for k, v in c.items()} for c in r["curve"]]
        r["evaluation"] = [{k: sig(v, 5) for k, v in c.items()} for c in r["evaluation"]]
        r["seconds"] = sig(r["seconds"], 4)
    # The playground runs seed 1 of each method, fixed in advance rather than the best seed.
    policies = {m: json.loads((folder / f"policy_{m}_1.json").read_text()) for m in ("ippo", "mappo", "bc", "dagger")}
    write("lab.json", dict(hyper=json.loads((folder / "hyper.json").read_text()), results=results))
    write("lab_policies.json", policies)


def build_reproduction():
    """Re-runs of recorded episodes (pipeline.reproduce), published as they came out, matches or not."""
    r = json.loads((ROOT / "results/reproduction.json").read_text())
    write("reproduction.json", dict(
        episodes=[dict(policy=e["policy"], seed=e["seed"], match=e["match"],
                       recorded=dict(zip(("interceptions", "weighted_protection", "safety_interventions"), e["recorded"])),
                       reproduced=dict(zip(("interceptions", "weighted_protection", "safety_interventions"), e["reproduced"])))
                  for e in r["episodes"]],
        validation=[dict(policy=v["policy"], episodes=v["episodes"], recorded=sig(v["recorded"]), reproduced=sig(v["reproduced"]))
                    for v in r["validation"]]))


def build_provenance():
    manifest = json.loads((ROOT / "PACKAGE_MANIFEST.json").read_text())
    data = {str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(OUT.rglob("*")) if p.is_file() and p.name != "provenance.json"}
    write("provenance.json", dict(
        package_created=manifest["created_utc"], checkpoints=len(manifest["checkpoints"]),
        archived_checkpoints=len(manifest["archived_checkpoints"]), data_files=data))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    build_models(build_runs())
    build_evaluation()
    build_replays()
    build_environment()
    build_lab()
    build_reproduction()
    build_provenance()
    print(sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) // 1024, "KiB in", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
