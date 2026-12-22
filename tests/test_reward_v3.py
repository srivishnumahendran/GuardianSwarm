import numpy as np
import pytest
from swarm.env import GuardianSwarmEnv


def freeze(env, positions):
    for drone, position in zip(env.aviary.drones, positions):
        env.aviary.resetBasePositionAndOrientation(drone.Id, position, [0, 0, 0, 1])
        env.aviary.resetBaseVelocity(drone.Id, [0, 0, 0], [0, 0, 0])
    env.positions = np.asarray(positions).copy()
    env.velocities = np.zeros((6, 3))
    env.aviary.step = lambda: None


def probe(version, all_failed=False):
    env = GuardianSwarmEnv({'weather': 'clear', 'reward_version': version})
    try:
        env.reset(seed=42)
        positions = env.positions.copy()
        if all_failed:
            positions[3:] = [[81, -20, 34], [81, 0, 34], [81, 20, 34]]
        else:
            positions[3] = [0, 0, 49]
        freeze(env, positions)
        out = env.step({a: np.zeros(4, np.float32) for a in env.agents})
        loss = float(sum(env.poi_values[env.targets[i]] for i in range(3)))
        return np.array(list(out[1].values())), env.episode_metrics(), env.events, loss
    finally:
        env.close()


def test_ceiling_risk_is_present_before_failure():
    old, _, _, _ = probe('v2')
    new, metrics, _, _ = probe('v3')
    assert new[0] < old[0]
    np.testing.assert_allclose(new[1:], old[1:])
    assert metrics['defender_failures'] == 0


def test_team_elimination_charges_unresolved_without_fake_outcomes():
    old, _, _, _ = probe('v2', True)
    new, metrics, events, expected = probe('v3', True)
    np.testing.assert_allclose(new, old - expected)
    assert metrics['unresolved_loss_penalty'] == expected
    assert metrics['interceptions'] == metrics['breaches'] == 0
    assert metrics['unresolved_rate'] == 1
    assert metrics['defender_horizontal_boundary_failures'] == 3
    assert any(e['event'] == 'team_eliminated' for e in events)


def test_reward_version_does_not_change_dynamics_or_observations():
    envs = [GuardianSwarmEnv({'weather': 'gusty', 'reward_version': v}) for v in ('v2', 'v3')]
    try:
        for env in envs: env.reset(seed=20002)
        for _ in range(20):
            outputs = [env.step({a: np.array([.1, -.2, 0, .1], np.float32) for a in env.agents}) for env in envs]
            np.testing.assert_allclose(envs[0].positions, envs[1].positions, atol=1e-8)
            for agent in envs[0].possible_agents:
                np.testing.assert_array_equal(outputs[0][0][agent], outputs[1][0][agent])
    finally:
        for env in envs: env.close()
