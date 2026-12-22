
import numpy as np
from swarm.safety import safe_action
from swarm.config import EnvConfig, load_config

def test_disabled_by_default():
    assert EnvConfig().safety_filter is False

def test_no_intervention_in_safe_corridor():
    a = np.array([.2, -.2, .5, 0.], np.float32)
    original = a.copy()
    result = safe_action(a, [0., 0., 34.],
                         [0., 0., 0.], 8., 3.)
    np.testing.assert_allclose(result, original)
    np.testing.assert_array_equal(a, original)

def test_horizontal_limit_both_signs():
    upper = safe_action(
        [1., 1., .3, 0.],
        [71., 71., 34.],
        [3., 3., 0.], 8., 3.
    )
    lower = safe_action(
        [-1., -1., .3, 0.],
        [-71., -71., 34.],
        [-3., -3., 0.], 8., 3.
    )
    assert upper[0] < 1. and upper[1] < 1.
    assert lower[0] > -1. and lower[1] > -1.
    assert upper[2] == lower[2] == np.float32(.3)

def test_ceiling_and_low_altitude():
    ceiling = safe_action(
        [0., 0., 0., 1.],
        [0., 0., 41.],
        [0., 0., 2.], 8., 3.
    )
    floor = safe_action(
        [0., 0., 0., -1.],
        [0., 0., 28.],
        [0., 0., -2.], 8., 3.
    )
    assert ceiling[3] < 1.
    assert floor[3] > -1.

def test_v6_configuration():
    cfg = load_config(
        "configs/main.yaml"
    )
    assert cfg["env"]["safety_filter"] is True
    assert cfg["env"]["reward_version"] == "v4"
    assert cfg["env"]["num_attackers"] == 3
    assert cfg["train"]["shared_policy"] is True
