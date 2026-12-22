import copy
import numpy as np
import pytest
import torch
from swarm.algorithms import make_algorithm
from swarm.shared_mappo import SharedMAPPO, team_gae


def make_rollout(agent):
    rng = np.random.default_rng(7)
    obs = rng.normal(0, .15, (12, 2, 3, 86)).astype(np.float32)
    obs[..., -1] = 1
    # A failed defender remains inactive while its teammates continue.
    obs[5:, :, 0, :] = 0
    _, logprob, raw = agent.act(obs)
    return dict(obs=obs, raw=raw, logprob=logprob, value=agent.values(obs),
                next_value=agent.values(obs), reward=rng.normal(-.1, .2, (12, 2, 3)).astype(np.float32),
                alive=(obs[..., -1] > .5).astype(np.float32),
                next_alive=(obs[..., -1] > .5).astype(np.float32),
                terminated=np.zeros((12, 2), np.float32), ended=np.zeros((12, 2), np.float32))


def test_team_credit_crosses_individual_failure_but_not_reset():
    zeros = np.zeros((2, 1, 3), np.float32)
    rollout = dict(reward=zeros.copy(), value=zeros.copy(), next_value=zeros.copy(),
                   terminated=np.array([[0], [1]], np.float32),
                   ended=np.array([[0], [1]], np.float32), next_alive=np.ones_like(zeros))
    rollout['reward'][0, 0, 0] = -3
    rollout['reward'][1, 0, :] = -9
    rollout['next_alive'][:, 0, 0] = 0
    advantage, _ = team_gae(rollout, {'gamma': .9, 'gae_lambda': 1.})
    # Team mean death cost -1 and future shared breach -9 both reach t=0.
    np.testing.assert_allclose(advantage[0], -9.1, atol=2e-6)
    rollout['ended'][0] = 1
    advantage, _ = team_gae(rollout, {'gamma': .9, 'gae_lambda': 1.})
    np.testing.assert_allclose(advantage[0], -1.)


def test_normalizer_preserves_raw_values_and_checkpoint():
    agent = SharedMAPPO('mappo', {'hidden': 32})
    obs = np.random.default_rng(3).normal(0, .1, (4, 3, 86)).astype(np.float32)
    before = agent.values(obs)
    agent._normalize_targets(np.array([-12., -4., 8., 15.]))
    np.testing.assert_allclose(before, agent.values(obs), atol=3e-6)
    clone = SharedMAPPO('mappo', {'hidden': 32})
    clone.load_state_dict(agent.state_dict())
    np.testing.assert_allclose(agent.values(obs), clone.values(obs))


def test_updates_shared_actor_and_critic_and_resumes():
    torch.manual_seed(5)
    cfg = {'shared_policy': True, 'hidden': 32, 'ppo_epochs': 2, 'minibatch_size': 16}
    agent = make_algorithm('mappo', cfg, 'cpu')
    assert isinstance(agent, SharedMAPPO)
    rollout = make_rollout(agent)
    before_actor = [p.detach().clone() for p in agent.actor.parameters()]
    before_critic = [p.detach().clone() for p in agent.critic.parameters()]
    losses = agent.update(rollout)
    assert np.isfinite(list(losses.values())).all()
    assert any(not torch.equal(x, p) for x, p in zip(before_actor, agent.actor.parameters()))
    assert any(not torch.equal(x, p) for x, p in zip(before_critic, agent.critic.parameters()))
    saved = copy.deepcopy(agent.state_dict())
    clone = make_algorithm('mappo', cfg, 'cpu')
    clone.load_state_dict(saved)
    np.testing.assert_allclose(agent.act(rollout['obs'], True)[0], clone.act(rollout['obs'], True)[0])
    np.testing.assert_allclose(agent.values(rollout['obs']), clone.values(rollout['obs']))
    rollout2 = make_rollout(agent)
    torch.manual_seed(91); agent.update(rollout2)
    torch.manual_seed(91); clone.update(rollout2)
    np.testing.assert_allclose(agent.act(rollout['obs'], True)[0], clone.act(rollout['obs'], True)[0])


def test_agent_identity_remains_available_and_old_factory_preserved():
    shared = make_algorithm('mappo', {'shared_policy': True, 'hidden': 32}, 'cpu')
    assert shared.actor.mean[0].in_features == 86
    assert shared.critic[0].in_features == 258
    original = make_algorithm('mappo', {'hidden': 32}, 'cpu')
    assert len(original.actors) == 3
    with pytest.raises(ValueError):
        shared.load_state_dict(original.state_dict())


def test_team_timeout_bootstraps():
    shape = (1, 1, 3)
    rollout = dict(reward=np.ones(shape, np.float32), value=np.zeros(shape, np.float32),
                   next_value=np.full(shape, 10., np.float32), next_alive=np.zeros(shape, np.float32),
                   terminated=np.zeros((1, 1), np.float32), ended=np.ones((1, 1), np.float32))
    advantage, _ = team_gae(rollout, {'gamma': .9, 'gae_lambda': .99})
    np.testing.assert_allclose(advantage, 10.)
