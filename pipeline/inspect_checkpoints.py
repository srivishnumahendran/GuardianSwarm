"""Record shapes and metadata of every checkpoint (hash-verified first). Needs torch.

    python -m pipeline.inspect_checkpoints --out results/checkpoints.json
"""
import argparse
import hashlib
import json
from pathlib import Path

from .pickle_scan import check

ROOT = Path(__file__).resolve().parents[1]


def tensors(obj, prefix=""):
    import torch
    if isinstance(obj, torch.Tensor):
        yield prefix, list(obj.shape)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from tensors(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from tensors(v, f"{prefix}[{i}]")


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="results/checkpoints.json")
    out = Path(p.parse_args().out)
    manifest = json.loads((ROOT / "PACKAGE_MANIFEST.json").read_text())
    known = {e["file"]: e["sha256"] for k in ("checkpoints", "archived_checkpoints") for e in manifest[k]}
    rows = []
    for path in sorted(ROOT.glob("checkpoints/*.pt")) + sorted(ROOT.glob("archive/checkpoints/*.pt")):
        rel = str(path.relative_to(ROOT))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if known.get(rel) != digest:
            raise SystemExit(f"Refusing to load {rel}: hash not in PACKAGE_MANIFEST.json")
        check(path)  # no code-executing imports in the pickle
        saved = torch.load(path, map_location="cpu", weights_only=False)
        agent = saved.get("agent", saved)
        shapes = dict(tensors(agent))
        rows.append(dict(
            file=rel, sha256=digest, bytes=path.stat().st_size, keys=sorted(map(str, saved))[:20],
            algorithm=saved.get("algorithm"), step=saved.get("step"), seed=saved.get("seed"),
            variant=agent.get("variant") if isinstance(agent, dict) else None,
            schema_version=saved.get("schema_version"),
            hidden=(saved.get("config") or {}).get("train", {}).get("hidden"),
            tensors=shapes, parameters=sum(int(torch.tensor(s).prod()) if s else 1 for s in shapes.values())))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r["file"], r["algorithm"], r["step"], r["variant"], r["parameters"])


if __name__ == "__main__":
    main()
