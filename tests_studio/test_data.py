"""Published data must agree with the original research records, and contain nothing private."""
import gzip
import hashlib
import json
import math
import re
from pathlib import Path

import pytest

from pipeline.build_data import RUN_NAMES, buckets, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
STUDIO = ROOT / "data/studio"


@pytest.mark.parametrize("source,run_id", [(k, v[0]) for k, v in RUN_NAMES.items()])
def test_runs_match_their_logs(source, run_id):
    d = json.loads((STUDIO / f"runs/{run_id}.json").read_text())
    updates, validation, episodes = (read_jsonl(ROOT / source / f"{n}.jsonl") for n in ("updates", "validation", "episodes"))
    s = d["summary"]
    assert s["steps"] == updates[-1]["step"] and s["episodes"] == len(episodes)
    assert d["validation"]["weighted_protection_score"] == pytest.approx([r["weighted_protection_score"] for r in validation], rel=1e-5)
    assert s["best_validation"] == pytest.approx(max(r["weighted_protection_score"] for r in validation))
    saved = [m["step"] for m in json.loads((STUDIO / "models.json").read_text()) if m["run"] == run_id and m["status"] == "supported"]
    assert s["best_step"] in saved, "the marked checkpoint is not the one that was saved"
    if d["bucket"] == 1:
        for key in ("policy_loss", "imitation_loss"):
            if key in d["updates"]:
                logged = [r.get(key) for r in updates]
                shown = d["updates"][key]
                assert [v is None for v in shown] == [v is None for v in logged]
                assert [v for v in shown if v is not None] == pytest.approx([v for v in logged if v is not None], rel=1e-5)
    logged = {k for r in updates for k in r}
    assert set(d["updates"]) <= logged, "a metric appears that the run never logged"
    rows = gzip.decompress((STUDIO / f"csv/{run_id}.updates.csv.gz").read_bytes()).decode().splitlines()
    assert len(rows) == len(updates) + 1


def test_buckets_average_without_inventing_values():
    rows = [dict(step=i, a=float(i)) if i % 2 else dict(step=i) for i in range(10)]
    out, size = buckets(rows, 5)
    assert size == 2 and [r["step"] for r in out] == [1, 3, 5, 7, 9] and out[0]["a"] == 1.0
    assert "a" not in buckets([dict(step=0), dict(step=1)], 1)[0][0]


def test_models_match_index_and_manifest(data):
    models = {m["file"]: m for m in data("models")}
    index = json.loads((ROOT / "checkpoints/INDEX.json").read_text())
    manifest = json.loads((ROOT / "PACKAGE_MANIFEST.json").read_text())
    assert len(models) == 20 and sum(m["status"] == "supported" for m in models.values()) == 9
    for e in index:
        assert models[e["file"]]["sha256"] == e["packaged_sha256"] and models[e["file"]]["step"] == e["step"]
    pairs = {frozenset([m["id"], *m["identical_to"]]) for m in models.values() if m["identical_to"]}
    assert len(pairs) == 3, "three archived pairs are byte-identical (EVIDENCE.md)"
    for e in manifest["archived_checkpoints"]:
        assert models[Path(e["file"]).name]["sha256"] == e["sha256"]


@pytest.mark.parametrize("entry", json.loads((ROOT / "checkpoints/INDEX.json").read_text()), ids=lambda e: e["file"])
def test_checkpoint_files_are_untouched(entry):
    path = ROOT / "checkpoints" / entry["file"]
    if not path.exists():
        pytest.skip("weights are not in the repository (docs/PUBLICATION.md)")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["packaged_sha256"]


def test_evaluation_is_balanced_and_consistent(data):
    e = data("evaluation")
    assert len(e["cells"]) == len(e["policies"]) * len(e["scenarios"])
    assert e["total_episodes"] == len(e["cells"]) * e["episodes_per_cell"]
    for c in e["cells"]:
        m = c["metrics"]
        total = sum(m[k]["mean"] for k in ("interception_rate", "breach_rate", "unresolved_rate", "intruder_failure_rate"))
        assert math.isclose(total, 1, abs_tol=1e-4), c["policy"]
    assert {h["mode"] for h in e["historical"]} == {"hybrid", "learned"}


def test_replays_agree_with_evaluation_rows(data):
    rows = gzip.decompress((STUDIO / "csv/evaluation.csv.gz").read_bytes()).decode().splitlines()
    head = rows[0].split(",")
    table = {(r["policy"], r["scenario"], int(r["episode_seed"])): r for r in (dict(zip(head, x.split(","))) for x in rows[1:])}
    for info in data("replays"):
        row = table[info["policy"], info["scenario"], info["seed"]]
        assert info["interception_rate"] == pytest.approx(float(row["interception_rate"]), abs=1e-5)


def test_replay_tracks_are_well_formed(data):
    for info in data("replays"):
        r = json.loads(gzip.decompress((STUDIO / f"replays/{info['id']}.json.gz").read_bytes()))
        t, n = r["track"], info["frames"]
        assert all(len(t[k]) == n for k in t) and t["step"][0] == 0 and t["step"] == sorted(set(t["step"]))
        assert t["step"][-1] == r["metrics"]["episode_length"]
        assert all(len(p) == 18 for p in t["pos"]) and all(e["step"] <= t["step"][-1] for e in r["events"])


def test_no_private_or_retired_text_is_published():
    banned = re.compile(r"/Users/|/home/|sagemaker|university|\bassignment\b|student id|marking rubric|\bsubmission\b"
                        r"|[\w.+-]+@[\w-]+\.(?:com|edu|au|org)", re.I)
    files = [p for p in STUDIO.rglob("*") if p.is_file()]
    assert files
    for p in files:
        raw = p.read_bytes()
        text = (gzip.decompress(raw) if p.suffix == ".gz" else raw).decode()
        hit = banned.search(text)
        assert not hit, f"{p.name}: {hit and hit.group()}"


def test_provenance_hashes(data):
    for name, digest in data("provenance")["data_files"].items():
        assert hashlib.sha256((STUDIO / name).read_bytes()).hexdigest() == digest, name


def test_written_claims_hold(data):
    """Sentences on the Overview, Evaluation and lab pages that are not computed in the browser."""
    e = data("evaluation")
    wp = {(c["policy"], c["scenario"]): c["metrics"]["weighted_protection_score"]["mean"] for c in e["cells"]}
    learned = [p for p in e["policies"] if p.split("_")[0] in ("ippo", "mappo", "mansac")]
    assert len(learned) == 9 and len(e["policies"]) == 12
    below_hover = [p for p in learned if wp[p, "standard"] < wp["hover", "standard"]]
    assert len(below_hover) > len(learned) / 2, "Overview: most learned policies do worse than hovering"
    assert "_v3_" in max(learned, key=lambda p: wp[p, "standard"]), "Overview: the best began by imitating pursuit"
    assert all(wp["pursuit", s] > max(wp[p, s] for p in learned) for s in e["scenarios"])
    models = {m["id"]: m for m in data("models")}
    mansac = [m["best_validation"] for m in models.values() if m["algorithm"] == "mansac" and m["status"] == "supported"]
    others = [m["best_validation"] for m in models.values() if m["algorithm"] in ("ippo", "mappo") and m["status"] == "supported"]
    assert max(mansac) < min(others), "Lab: MANSAC's validation scores were the lowest"
