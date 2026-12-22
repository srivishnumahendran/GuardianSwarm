"""Check the actual installed runtime before spending time on experiments."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import importlib.metadata as md
import json
import platform
import time
import numpy as np
import torch
from swarm.env import GuardianSwarmEnv
from swarm.algorithms import make_algorithm


def main():
    torch.set_num_threads(1)
    report=dict(python=sys.version,platform=platform.platform(),cuda_available=torch.cuda.is_available(),torch=torch.__version__,
        packages={p:md.version(p) for p in ["numpy","PyFlyt","pybullet","gymnasium","pettingzoo","numba","streamlit"]})
    if torch.cuda.is_available():
        report["gpu"]=torch.cuda.get_device_name(0)
        test=torch.ones((8,8),device="cuda")@torch.ones((8,8),device="cuda")
        assert torch.isfinite(test).all()
    env=GuardianSwarmEnv({"weather":"clear","max_steps":20})
    start=time.monotonic()
    try:
        obs,_=env.reset(seed=7)
        for _ in range(20):
            obs,rewards,term,trunc,info=env.step({a:np.zeros(4,dtype=np.float32) for a in env.agents})
            assert all(env.observation_space(a).contains(obs[a]) for a in obs)
        assert env.agents==[]
        frame=env.render();assert frame.shape==(540,960,3)
        for algorithm in ["ippo","mappo","mansac"]:
            agent=make_algorithm(algorithm,{"hidden":64},"cuda" if torch.cuda.is_available() else "cpu")
            action=agent.act(np.stack(list(obs.values()))[None])[0]
            assert action.shape==(1,3,4) and np.isfinite(action).all()
        report["checks"]="physics, observations, time limit, headless rendering, three policy forward passes: PASS"
        report["first_run_seconds"]=time.monotonic()-start
    finally:env.close()
    Path("verification").mkdir(exist_ok=True)
    Path("verification/preflight_local.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=="__main__":main()
