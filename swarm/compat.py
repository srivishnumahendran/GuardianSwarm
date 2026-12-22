"""Semantic compatibility checks between a checkpoint and the current source tree.

File hashes alone cannot decide whether a frozen policy may still be evaluated:
training, reporting and UI code changes do not affect what a policy observes or
does, while a change to the observation builder does. The checks below compare
only the parts that define a policy's inputs and outputs.
"""
import ast
import hashlib
from pathlib import Path

# Members of GuardianSwarmEnv that define what a policy observes and acts on.
OBSERVATION_MEMBERS = (
    "observation_space",
    "action_space",
    "_nearby_obstacles",
    "_observations",
)

# Files that define the network architecture and the observation dimension.
ARCHITECTURE_FILES = (
    "swarm/config.py",
    "swarm/map_config.py",
    "swarm/models.py",
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _member_sources(path, class_name, members):
    """Return the source text of the named methods, in declaration order."""
    text = Path(path).read_text()
    tree = ast.parse(text)
    cls = next(
        (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name),
        None,
    )
    if cls is None:
        raise ValueError(f"{class_name} not found in {path}")
    found = {}
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name in members:
            found[node.name] = ast.get_source_segment(text, node) or ""
    missing = [m for m in members if m not in found]
    if missing:
        raise ValueError(f"{class_name} is missing {missing}")
    return "\n".join(found[m] for m in members)


def observation_signature(env_path):
    """Hash of the code that builds observations and action spaces.

    Reward, metric and reporting changes leave this hash untouched; a change to
    what a policy sees changes it.
    """
    return hashlib.sha256(
        _member_sources(env_path, "GuardianSwarmEnv", OBSERVATION_MEMBERS).encode()
    ).hexdigest()


def compatibility_report(saved, root, observation_source=None):
    """Compare a checkpoint with the source tree at `root`.

    Returns a report with `ok`, `blocking` problems and the current
    `observation_signature`.
    """
    root = Path(root)
    blocking = []
    report = dict(ok=True, blocking=blocking)

    stored = saved.get("observation_signature")
    current = observation_signature(
        observation_source or root / "swarm" / "env.py"
    )
    report["observation_signature"] = current
    if stored is None:
        report["blocking"].append(
            "Checkpoint predates observation-signature records; "
            "observation code could not be compared."
        )
    elif stored != current:
        blocking.append(
            "Observation code changed since training: the policy may read a "
            "different observation than it was trained on."
        )

    manifest = saved.get("source_manifest") or {}
    for relative in ARCHITECTURE_FILES:
        path = root / relative
        if not path.exists():
            blocking.append(f"Missing source file: {relative}")
            continue
        if manifest and relative in manifest:
            if manifest[relative] != sha256_file(path):
                blocking.append(
                    f"Architecture source changed since training: {relative}"
                )
    return report
