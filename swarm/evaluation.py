"""Shared evaluation runner for command line, validation and GUI."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .env import GuardianSwarmEnv, REL_SCALE, VEL_SCALE
from .algorithms import make_algorithm
from .compat import compatibility_report

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# Beyond tensors, checkpoints hold only plain NumPy arrays; allow those and nothing else.
_NUMPY_SAFE=[np.ndarray,np.dtype,np.core.multiarray._reconstruct,np.core.multiarray.scalar]+[type(np.dtype(t)) for t in
    ("bool","int8","int16","int32","int64","uint8","uint16","uint32","uint64","float16","float32","float64")]


def load_policy(path,device="cpu"):
    # Only load checkpoints produced by this project / otherwise trusted sources. weights_only=True uses PyTorch's
    # restricted unpickler, which refuses code; it narrows the risk but is no reason to open untrusted files.
    with torch.serialization.safe_globals(_NUMPY_SAFE):
        checkpoint=torch.load(path,map_location=device,weights_only=True)
    if checkpoint.get("schema_version")!=2:raise ValueError("Unsupported checkpoint schema")
    agent_state=checkpoint.get("agent") or {}
    variant=agent_state.get("variant") if isinstance(agent_state,dict) else None
    agent=make_algorithm(checkpoint["algorithm"],checkpoint["config"]["train"],device,variant)
    agent.load_state_dict(agent_state,training=False)
    checkpoint["compatibility"]=compatibility_report(checkpoint,PROJECT_ROOT)
    return agent,checkpoint


def baseline_actions(obs,name,rng,config):
    if name=="random":return rng.uniform(-1,1,(3,4)).astype(np.float32)
    actions=np.zeros((3,4),np.float32)
    if name=="hover":return actions
    for j,o in enumerate(obs):
        if o[-1]<.5:continue
        # Intruder slots are first in each defender's local observation.
        candidates=[]
        for i in range(3):
            start=6+i*7
            if o[start+6]>.5:
                relative=o[start:start+3]*REL_SCALE
                candidates.append((np.linalg.norm(relative),relative))
        if candidates:
            relative=min(candidates,key=lambda x:x[0])[1]
            # Pure pursuit, identical limited observations to the learned actors.
            speed=config.get("defender_speed",8.)
            horizontal=relative[:2]/max(np.linalg.norm(relative[:2]),1e-6)*speed
            actions[j]=[horizontal[0]/speed,horizontal[1]/speed,0,np.clip(relative[2],-3,3)/config.get("vertical_speed",3.)]
        else:
            # Patrol from own position toward an assigned public asset, then hover.
            p=o[:3]*[80,80,50]
            poi_start=41+(j%5)*4
            delta=o[poi_start:poi_start+3]*REL_SCALE
            actions[j,:2]=np.clip(delta[:2]/10.,-1,1)
            actions[j,3]=np.clip((34-p[2])/5.,-1,1)
    return actions


def run_episode(config,policy,seed,record=False,video_path=None,frame_stride=4):
    env=GuardianSwarmEnv(config,render_mode="rgb_array" if video_path else None)
    writer=None;frames=[]
    try:
        obs,_=env.reset(seed=int(seed));total=np.zeros(3);rng=np.random.default_rng(seed+987654)
        if record:frames.append(env.snapshot())
        if video_path:
            import imageio.v2 as imageio
            Path(video_path).parent.mkdir(parents=True,exist_ok=True)
            writer=imageio.get_writer(str(video_path),fps=max(1,round(1/env.dt/frame_stride)),macro_block_size=2)
            writer.append_data(env.render())
        while env.agents:
            x=np.stack([obs[a] for a in env.possible_agents])
            action=baseline_actions(x,policy,rng,config) if isinstance(policy,str) else policy.act(x[None],True)[0][0]
            action=action*(x[:,-1]>.5)[:,None]
            obs,reward,term,trunc,info=env.step(dict(zip(env.possible_agents,action)))
            total+=np.array(list(reward.values()))
            if record and (env.step_count%frame_stride==0 or not env.agents):frames.append(env.snapshot())
            if writer and (env.step_count%frame_stride==0 or not env.agents):writer.append_data(env.render())
        metrics=env.episode_metrics()
        metrics.update(episode_return=float(total.mean()),episode_seed=int(seed),weather=env.weather)
        replay=dict(schema_version=2,config=config,seed=int(seed),frames=frames,events=env.events,metrics=metrics)
        return metrics,replay
    finally:
        if writer:writer.close()
        env.close()


def sha256_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()
