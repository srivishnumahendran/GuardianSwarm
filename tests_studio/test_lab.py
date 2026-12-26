"""The cooperative lab environment."""
import json
from pathlib import Path

import pytest

from lab.commons import ITEMS, MAX_STEPS, OBS_DIM, SIZE, Commons, Rng, scripted

FIXTURES = json.loads((Path(__file__).resolve().parents[1] / "web/src/lab/fixtures.json").read_text())


@pytest.mark.parametrize("agents", [2, 4, 6])
@pytest.mark.parametrize("policy", ["random", "greedy", "coordinated"])
def test_invariants(policy, agents):
    for seed in range(10):
        env, rng = Commons(agents), Rng(seed)
        obs = env.reset(seed)
        assert len(set(env.pos) | set(env.items)) == agents + ITEMS
        while not env.done:
            obs, rewards, _ = env.step(scripted(env, policy, rng))
            assert len(set(env.pos)) == agents, "two agents share a cell"
            assert all(0 <= v < SIZE for p in env.pos for v in p)
            assert all(len(o) == OBS_DIM and all(-1 <= v <= 1 for v in o) for o in obs) and len(rewards) == agents
        assert sum(env.collected) + len(env.items) == ITEMS and env.t <= MAX_STEPS


def test_swaps_and_contested_cells_are_blocked():
    env = Commons(2)
    env.reset(0)
    env.items = [(9, 9)]
    env.pos = [(1, 1), (2, 1)]
    env.step([3, 4])
    assert env.pos == [(1, 1), (2, 1)] and env.collisions == 2
    env.pos = [(1, 1), (3, 1)]
    env.step([3, 4])
    assert env.pos == [(1, 1), (3, 1)] and env.collisions == 4


@pytest.mark.parametrize("share,expected", [(0, (1, 0)), (1, (.5, .5)), (.5, (.75, .25))])
def test_reward_sharing(share, expected):
    env = Commons(2, share=share)
    env.reset(0)
    env.pos, env.items = [(1, 1), (5, 5)], [(2, 1), (9, 9)]
    _, rewards, _ = env.step([3, 0])
    assert rewards == pytest.approx([e - .01 for e in expected])


def test_fixtures_are_current():
    for f in FIXTURES["episodes"]:
        env, rng = Commons(f["agents"]), Rng(f["seed"] + 1)
        assert env.reset(f["seed"]) == f["first_obs"]
        while not env.done:
            env.step(scripted(env, f["policy"], rng))
        assert (env.collisions, env.collected, env.t) == (f["collisions"], f["collected"], len(f["steps"]))


@pytest.mark.parametrize("agents", [1, 7])
def test_agent_count_is_bounded(agents):
    with pytest.raises(ValueError):
        Commons(agents)
