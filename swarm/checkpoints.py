"""The nine pre-trained policies shipped with the project.

Three algorithms (IPPO, MAPPO, MANSAC) times three training variants each.
Every entry points at a checkpoint in ``checkpoints/`` and records the recipe
that produced it, so the application and the evaluation CLI describe a policy
the same way.
"""
from dataclasses import dataclass
from pathlib import Path

CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"


@dataclass(frozen=True)
class CheckpointEntry:
    file: str
    algorithm: str
    variation: str
    title: str
    recipe: str
    steps: int
    seed: int
    best_validation: float
    source_run: str
    notes: str

    @property
    def path(self):
        return CHECKPOINT_DIR / self.file

    @property
    def exists(self):
        return self.path.is_file()


ENTRIES = (
    CheckpointEntry(
        file="ippo_v1_independent_250k_best.pt",
        algorithm="ippo",
        variation="v1",
        title="IPPO v1 - independent PPO, curriculum, 250k (best)",
        recipe="Independent PPO, three actor/critic pairs, 3v1 -> 3v2 -> 3v3 curriculum, 250,000 transitions.",
        steps=102400,
        seed=11,
        best_validation=0.16060606060606059,
        source_run="main/ippo/seed_11",
        notes="Validation-selected checkpoint of the completed 250k run.",
    ),
    CheckpointEntry(
        file="ippo_v2_independent_250k_final.pt",
        algorithm="ippo",
        variation="v2",
        title="IPPO v2 - independent PPO, curriculum, 250k (final)",
        recipe="Same run as v1, taken at the last training step instead of the validation-selected step.",
        steps=250000,
        seed=11,
        best_validation=0.16060606060606059,
        source_run="main/ippo/seed_11",
        notes="Final-step policy of the same 250k run.",
    ),
    CheckpointEntry(
        file="ippo_v3_dagger_warmstart_12k_best.pt",
        algorithm="ippo",
        variation="v3",
        title="IPPO v3 - DAgger warm start, 12k",
        recipe="Independent PPO warm-started from the Option A behaviour-cloned teacher, 12,288 transitions.",
        steps=6144,
        seed=11,
        best_validation=0.22997835497835495,
        source_run="optiona/ippo_dagger_12k_seed_11",
        notes="Short warm-start pilot; trained in the Option A environment, not the V8 curriculum.",
    ),
    CheckpointEntry(
        file="mappo_v1_shared_individual_250k_best.pt",
        algorithm="mappo",
        variation="v1",
        title="MAPPO v1 - shared actor, individual critics, 250k (best)",
        recipe="One shared actor, three critic heads, 75% individual / 25% team reward, 250,000 transitions.",
        steps=40960,
        seed=11,
        best_validation=0.13333333333333333,
        source_run="main/mappo/seed_11",
        notes="Validation-selected checkpoint of the completed 250k run.",
    ),
    CheckpointEntry(
        file="mappo_v2_shared_individual_250k_final.pt",
        algorithm="mappo",
        variation="v2",
        title="MAPPO v2 - shared actor, individual critics, 250k (final)",
        recipe="Same run as v1, taken at the last training step instead of the validation-selected step.",
        steps=250000,
        seed=11,
        best_validation=0.13333333333333333,
        source_run="main/mappo/seed_11",
        notes="Final-step policy of the same 250k run.",
    ),
    CheckpointEntry(
        file="mappo_v3_shared_team_v4_dagger_12k_best.pt",
        algorithm="mappo",
        variation="v3",
        title="MAPPO v3 - shared actor, team critic, 12k",
        recipe="Option A shared-team MAPPO: one shared actor, one central team critic, DAgger initialisation.",
        steps=3072,
        seed=81,
        best_validation=0.19227994227994227,
        source_run="optiona/mappo_shared_team_v4_12k_seed_81",
        notes="Different critic architecture from v1/v2; trained in the Option A environment.",
    ),
    CheckpointEntry(
        file="mansac_v1_independent_250k_best.pt",
        algorithm="mansac",
        variation="v1",
        title="MANSAC v1 - independent actors, twin Q, curriculum, 250k (best)",
        recipe="Three stochastic actors with state-dependent log sigma, three centralized twin-Q pairs, 250,000 transitions.",
        steps=194560,
        seed=11,
        best_validation=0.04285714285714286,
        source_run="main/mansac/seed_11",
        notes="Validation-selected checkpoint of the completed 250k run.",
    ),
    CheckpointEntry(
        file="mansac_v2_independent_250k_final.pt",
        algorithm="mansac",
        variation="v2",
        title="MANSAC v2 - independent actors, twin Q, curriculum, 250k (final)",
        recipe="Same run as v1, taken at the last training step instead of the validation-selected step.",
        steps=250000,
        seed=11,
        best_validation=0.04285714285714286,
        source_run="main/mansac/seed_11",
        notes="Final-step policy of the same 250k run.",
    ),
    CheckpointEntry(
        file="mansac_v3_dagger_warmstart_12k_best.pt",
        algorithm="mansac",
        variation="v3",
        title="MANSAC v3 - DAgger warm start, 12k",
        recipe="MANSAC warm-started from the Option A behaviour-cloned teacher, 12,288 transitions.",
        steps=12288,
        seed=11,
        best_validation=0.0,
        source_run="optiona/mansac_dagger_12k_seed_11",
        notes="DAgger warm-start pilot trained in the Option A environment.",
    ),
)

BY_ALGORITHM = {
    algorithm: tuple(entry for entry in ENTRIES if entry.algorithm == algorithm)
    for algorithm in ("ippo", "mappo", "mansac")
}

ALGORITHM_LABELS = {"ippo": "IPPO", "mappo": "MAPPO", "mansac": "MANSAC"}


def available():
    """Return the entries whose checkpoint file is present."""
    return tuple(entry for entry in ENTRIES if entry.exists)
