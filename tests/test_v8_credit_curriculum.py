
import numpy as np
from swarm.algorithms import make_algorithm
from swarm.shared_mappo import blended_gae
from swarm.curriculum import stage_for_step
from swarm.config import load_config


def test_individual_and_team_credit():
    reward = np.array([[[1., 0., 0.]]], np.float32)
    zero = np.zeros_like(reward)

    rollout = dict(
        reward=reward,
        value=zero,
        next_value=zero,
        next_alive=np.ones_like(zero),
        terminated=np.ones((1, 1)),
        ended=np.ones((1, 1))
    )

    adv, _ = blended_gae(
        rollout,
        {"individual_reward_weight": .75}
    )

    np.testing.assert_allclose(
        adv,
        [[[.8333333333, .0833333333, .0833333333]]],
        atol=1e-6
    )


def test_three_defender_critic_heads():
    agent = make_algorithm(
        "mappo",
        {"shared_policy": True, "hidden": 32},
        "cpu"
    )

    assert agent.critic[-1].out_features == 3

    obs = np.zeros((2, 3, 86), np.float32)
    obs[:, :, -1] = 1

    assert agent.values(obs).shape == (2, 3)
    assert agent.act(obs, True)[0].shape == (2, 3, 4)


def test_three_stage_curriculum():
    cfg = load_config(
        "configs/main.yaml"
    )

    for step, expected in (
        (0, 1),
        (50000, 2),
        (100000, 3),
    ):
        override, _ = stage_for_step(
            step, cfg["train"], cfg["env"]
        )

        assert override["num_attackers"] == expected


def test_no_imitation_learning():
    cfg = load_config(
        "configs/main.yaml"
    )

    assert not cfg["train"].get("teacher_bootstrap")
    assert not cfg["train"].get("imitation_coef")
    assert cfg["train"]["individual_reward_weight"] == .75
