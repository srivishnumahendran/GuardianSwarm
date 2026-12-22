import numpy as np
import pytest
import torch
from swarm.algorithms import Replay, gae, make_algorithm
from swarm.models import Actor


def test_gae_terminations_and_time_limits():
    r=np.ones((2,1,3),np.float32);v=np.zeros_like(r);nv=np.full_like(r,10.)
    term=np.array([[0],[1]],np.float32);end=np.ones((2,1),np.float32);alive=np.ones_like(r)
    a,_=gae(r,v,nv,term,end,alive,.9,.95)
    np.testing.assert_allclose(a[0],10.)  # time limit bootstraps, but trace stops
    np.testing.assert_allclose(a[1],1.)  # true terminal has no bootstrap
    alive[:]=0;a,_=gae(r,v,nv,term,end,alive,.9,.95)
    np.testing.assert_allclose(a,1.)


def test_squashed_logprob_finite_and_consistent():
    actor=Actor(32);obs=torch.zeros(12,86)
    action,lp,raw=actor.sample(obs)
    assert torch.isfinite(lp).all() and torch.all(action.abs()<=1)
    torch.testing.assert_close(lp,actor.log_prob(actor.distribution(obs),raw))
    raw=torch.full((12,4),30.)
    assert torch.isfinite(actor.log_prob(actor.distribution(obs),raw)).all()


@pytest.mark.parametrize("name",["ippo","mappo"])
def test_ppo_update_and_roundtrip(name):
    torch.manual_seed(4)
    agent=make_algorithm(name,{"hidden":32,"ppo_epochs":2,"minibatch_size":8},"cpu")
    obs=np.random.default_rng(1).normal(0,.1,(16,2,3,86)).astype(np.float32);obs[:,:,:,-1]=1
    act,lp,raw=agent.act(obs)
    before=[p.detach().clone() for p in agent.actors.parameters()]
    roll=dict(obs=obs,raw=raw,logprob=lp,value=agent.values(obs),next_value=np.zeros((16,2,3),np.float32),
        reward=np.ones((16,2,3),np.float32)*.2,terminated=np.zeros((16,2),np.float32),ended=np.zeros((16,2),np.float32),
        alive=np.ones((16,2,3),np.float32),next_alive=np.ones((16,2,3),np.float32))
    losses=agent.update(roll)
    assert all(np.isfinite(list(losses.values())))
    assert any(not torch.equal(x,p) for x,p in zip(before,agent.actors.parameters()))
    clone=make_algorithm(name,{"hidden":32},"cpu");clone.load_state_dict(agent.state_dict())
    np.testing.assert_allclose(agent.act(obs,True)[0],clone.act(obs,True)[0])
    assert agent.critics[0][0].in_features==(86 if name=="ippo" else 258)
    assert agent.actors[0].mean[0].weight.data_ptr()!=agent.actors[1].mean[0].weight.data_ptr()


def test_mansac_updates_actors_critics_and_targets():
    torch.manual_seed(3);agent=make_algorithm("mansac",{"hidden":32},"cpu")
    obs=torch.rand((32,3,86))*.1;obs[:,:,-1]=1
    batch=dict(obs=obs,next_obs=obs*.9,action=torch.rand(32,3,4)*2-1,reward=torch.ones(32,3),
        terminated=torch.zeros(32),alive=torch.ones(32,3),next_alive=torch.ones(32,3))
    before=[p.detach().clone() for p in agent.actors.parameters()]
    targets=[p.detach().clone() for p in agent.targets.parameters()]
    loss=agent.update(batch)
    assert all(np.isfinite(list(loss.values())))
    assert any(not torch.equal(x,p) for x,p in zip(before,agent.actors.parameters()))
    assert any(not torch.equal(x,p) for x,p in zip(targets,agent.targets.parameters()))
    assert all(not p.requires_grad for p in agent.targets.parameters())
    clone=make_algorithm("mansac",{"hidden":32},"cpu");clone.load_state_dict(agent.state_dict())
    np.testing.assert_allclose(agent.act(obs.numpy(),True)[0],clone.act(obs.numpy(),True)[0])


def test_replay_wrap_and_rng_restore():
    replay=Replay(5,3)
    for i in range(8):
        replay.add(obs=np.ones((1,3,86))*i,next_obs=np.ones((1,3,86))*(i+1),action=np.zeros((1,3,4)),
            reward=np.ones((1,3))*i,terminated=np.zeros(1),alive=np.ones((1,3)),next_alive=np.ones((1,3)))
    clone=Replay(5,9);clone.load_state_dict(replay.state_dict())
    assert replay.size==5 and replay.pos==3
    a,b=replay.sample(12,"cpu"),clone.sample(12,"cpu")
    for key in a:torch.testing.assert_close(a[key],b[key])
    assert a["reward"].min()>=3
