
import numpy as np
from swarm.config import OBS_DIM
from swarm.env import GuardianSwarmEnv
from swarm.algorithms import make_algorithm

def test_obstacle_channels_and_models():
    env = GuardianSwarmEnv({
        "weather": "clear",
        "max_steps": 12
    })

    try:
        observations, _ = env.reset(seed=123)

        assert OBS_DIM == 86
        assert env.state().shape == (258,)

        for observation in observations.values():
            assert observation.shape == (86,)
            assert observation[-1] == 1

        x = np.stack([
            observations[a]
            for a in env.possible_agents
        ])[None]

        for name in ("ippo", "mappo", "mansac"):
            agent = make_algorithm(
                name, {"hidden": 32}, "cpu"
            )
            actions = agent.act(x, True)[0]

            assert actions.shape == (1, 3, 4)
            assert np.isfinite(actions).all()

        env.positions[3] = np.array([
            30., -8., 26.
        ])

        observation = env._observations()[
            "defender_0"
        ]

        nearby = observation[73:85].reshape(3, 4)

        assert np.isfinite(nearby).all()
        assert np.any(nearby[:, 2] < 0)
        assert observation[-1] == 1

    finally:
        env.close()
