"""The shipped curriculum schedule and the rules that validate it."""
import pytest
from swarm.config import load_config
from swarm.curriculum import stage_for_step

CONFIG = "configs/main.yaml"


def test_curriculum_schedule():
    cfg = load_config(CONFIG)
    env, train = cfg["env"], cfg["train"]

    assert stage_for_step(0, train, env) == (
        {"weather": "clear", "spawn_jitter": 0.0, "num_attackers": 1},
        "one_intruder",
    )

    assert stage_for_step(50000, train, env) == (
        {"weather": "clear", "spawn_jitter": 4.0, "num_attackers": 2},
        "two_intruders",
    )

    assert stage_for_step(100000, train, env) == (
        {
            "weather": env["weather"],
            "spawn_jitter": env["spawn_jitter"],
            "num_attackers": env["num_attackers"],
        },
        "full",
    )


def test_full_stage_uses_original_environment():
    cfg = load_config(CONFIG)
    overrides, stage = stage_for_step(100000, cfg["train"], cfg["env"])

    assert stage == "full"
    assert overrides["weather"] == cfg["env"]["weather"]
    assert overrides["spawn_jitter"] == cfg["env"]["spawn_jitter"]
    assert cfg["env"]["num_attackers"] == 3
    assert cfg["env"]["safety_filter"] is True
    assert cfg["train"]["shared_policy"] is True


def test_curriculum_milestones_are_absolute():
    cfg = load_config(CONFIG)
    cfg["train"]["total_steps"] = 1000000

    assert stage_for_step(100000, cfg["train"], cfg["env"])[1] == "full"


def test_invalid_curriculum_rejected():
    cfg = load_config(CONFIG)

    cfg["train"]["curriculum"][0]["weather"] = "unknown"

    with pytest.raises(ValueError):
        stage_for_step(0, cfg["train"], cfg["env"])
