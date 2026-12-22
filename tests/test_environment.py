import numpy as np
import pytest
from pettingzoo.test import parallel_api_test
from swarm.env import GuardianSwarmEnv, swept_distance


@pytest.fixture
def env():
    e=GuardianSwarmEnv({"weather":"clear","max_steps":12})
    e.reset(seed=42)
    yield e
    e.close()


def zeros(e):return {a:np.zeros(4,np.float32) for a in e.agents}


def freeze_at(e,positions):
    for i,p in enumerate(positions):
        e.aviary.resetBasePositionAndOrientation(e.aviary.drones[i].Id,p,[0,0,0,1])
        e.aviary.resetBaseVelocity(e.aviary.drones[i].Id,[0,0,0],[0,0,0])
    e.positions=np.array(positions,dtype=float)
    e.velocities=np.zeros((6,3))
    e.aviary.step=lambda:None


def test_parallel_contract():
    e=GuardianSwarmEnv({"weather":"clear","max_steps":8})
    try:parallel_api_test(e,num_cycles=20)
    finally:e.close()


def test_same_seed_determinism(env):
    a,_=env.reset(seed=55)
    for _ in range(5):a,*_=env.step(zeros(env))
    p=env.positions.copy()
    b,_=env.reset(seed=55)
    for _ in range(5):b,*_=env.step(zeros(env))
    np.testing.assert_allclose(p,env.positions,atol=1e-7)
    for k in a:np.testing.assert_allclose(a[k],b[k],atol=1e-7)


def test_seed_changes_spawns(env):
    env.reset(seed=1);p=env.positions.copy();env.reset(seed=2)
    assert not np.array_equal(p,env.positions)


def test_timeout_bootstrap_state(env):
    for _ in range(12):obs,rewards,term,trunc,info=env.step(zeros(env))
    assert not any(term.values()) and all(trunc.values())
    assert not env.agents
    assert all(o[-1]==1 for o in obs.values())
    assert env.step({})==({},{},{},{},{})


def test_no_hidden_target_leak(env):
    a=env._observations();env.targets=(env.targets+1)%5;b=env._observations()
    for k in a:np.testing.assert_array_equal(a[k],b[k])


def test_fog_masks_far_intruder(env):
    env.positions[3]=[0,0,34];env.positions[0]=[40,0,34]
    env.sensor_multiplier=1.;clear=env._observations()["defender_0"]
    env.sensor_multiplier=.5;fog=env._observations()["defender_0"]
    assert clear[12]==1 and fog[12]==0
    assert not fog[6:12].any()


@pytest.mark.parametrize("bad",[np.array([np.nan,0,0,0]),np.array([2,0,0,0]),np.zeros(3)])
def test_invalid_actions_fail_fast(env,bad):
    actions=zeros(env);actions["defender_0"]=bad
    with pytest.raises(ValueError):env.step(actions)


def test_capture_once_and_outcome_accounting(env):
    p=env.positions.copy();p[0]=p[3]+[1,0,0];freeze_at(env,p)
    _,r,_,_,_=env.step(zeros(env))
    assert env.metrics["interceptions"]==1 and env.status[0]=="intercepted"
    assert not env.alive[0] and all(v>0 for v in r.values())
    env.step(zeros(env));assert env.metrics["interceptions"]==1
    m=env.episode_metrics()
    assert sum(m[k] for k in ["interception_rate","breach_rate","unresolved_rate","intruder_failure_rate"])==pytest.approx(1)


def test_breach_is_not_interception(env):
    p=env.positions.copy();p[0]=env.poi_positions[env.targets[0]];freeze_at(env,p)
    env.step(zeros(env))
    assert env.status[0]=="breached" and env.metrics["interceptions"]==0
    assert len(env.breached_assets)==1


def test_intruder_failure_never_awards_capture(env):
    p=env.positions.copy();p[0]=[81,0,34];freeze_at(env,p)
    env.step(zeros(env));m=env.episode_metrics()
    assert m["intruder_failures"]==1 and m["interceptions"]==0
    assert m["weighted_protection_score"]==0


def test_no_defenders_is_terminal(env):
    p=env.positions.copy();p[3:]=[[81,-20,34],[81,0,34],[81,20,34]];freeze_at(env,p)
    obs,_,term,trunc,_=env.step(zeros(env))
    assert all(term.values()) and not any(trunc.values())
    assert all(not o.any() for o in obs.values())


def test_single_intruder_slots(env):
    e=GuardianSwarmEnv({"num_attackers":1,"weather":"clear"})
    try:
        o,_=e.reset(seed=3)
        assert e.status[1:]==["inactive","inactive"]
        assert all(not x[13:27].any() for x in o.values())
    finally:e.close()


def test_swept_capture_catches_crossing():
    assert swept_distance(np.array([-5.,0,0]),np.array([5.,0,0]),np.zeros(3),np.zeros(3))==0


def test_headless_frame(env):
    frame=env.render()
    assert frame.shape==(540,960,3) and frame.dtype==np.uint8 and frame.std()>10
