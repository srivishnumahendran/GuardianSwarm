"""Measure physics throughput on the user's machine; excludes training updates."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import time
import json
import numpy as np
from swarm.vector import EnvPool


def main():
    p=argparse.ArgumentParser();p.add_argument("--num-envs",type=int,default=2);p.add_argument("--steps",type=int,default=200)
    a=p.parse_args()
    if a.num_envs<1 or a.steps<1:p.error("Counts must be positive")
    pool=EnvPool({"weather":"clear","max_steps":a.steps+20},a.num_envs,True)
    try:
        pool.reset([40000+i for i in range(a.num_envs)])
        actions=np.zeros((a.num_envs,3,4),np.float32)
        for _ in range(10):pool.step(actions)
        t=time.monotonic()
        for step in range(a.steps):
            _,_,term,trunc,_=pool.step(actions)
            for i in range(a.num_envs):
                if term[i] or trunc[i]:pool.reset_one(i,40000+i+step*a.num_envs)
        elapsed=time.monotonic()-t;rate=a.steps*a.num_envs/elapsed
        print(json.dumps(dict(environment_transitions_per_second=rate,workers=a.num_envs,
            physics_only_hours_per_250000_steps=250000/rate/3600,
            note="Add optimizer, evaluation, checkpoint and reset overhead. Benchmark CPU and GPU separately for training."),indent=2))
    finally:pool.close()


if __name__=="__main__":main()
