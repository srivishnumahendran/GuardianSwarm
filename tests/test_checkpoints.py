"""The nine packaged policies load, match the registry and pass compatibility checks."""
from pathlib import Path

import pytest
import torch

from swarm.algorithms import make_algorithm
from swarm.checkpoints import ENTRIES, available
from swarm.compat import compatibility_report

ROOT = Path(__file__).resolve().parents[1]


def test_nine_policies_are_registered():
    assert len(ENTRIES) == 9
    assert {entry.algorithm for entry in ENTRIES} == {"ippo", "mappo", "mansac"}
    for algorithm in ("ippo", "mappo", "mansac"):
        assert len([e for e in ENTRIES if e.algorithm == algorithm]) == 3


def test_every_registered_policy_is_present():
    assert len(available()) == 9


@pytest.mark.parametrize("entry", ENTRIES, ids=lambda entry: entry.file)
def test_policy_loads_and_matches_the_registry(entry):
    saved = torch.load(entry.path, map_location="cpu", weights_only=False)
    assert saved["algorithm"] == entry.algorithm
    assert saved["step"] == entry.steps
    assert saved["seed"] == entry.seed
    agent = make_algorithm(
        saved["algorithm"], saved["config"]["train"], "cpu", saved["agent"].get("variant")
    )
    agent.load_state_dict(saved["agent"], training=False)
    report = compatibility_report(saved, ROOT)
    assert report["ok"], report["blocking"]
