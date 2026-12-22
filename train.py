"""Train one reproducible run. See README.md and docs/EXPERIMENTS.md."""
import argparse
import json
import os
from pathlib import Path
import platform
import random
import signal
import subprocess
import sys
import time
import numpy as np
import torch
from swarm.algorithms import Replay, make_algorithm
from swarm.config import load_config
from swarm.evaluation import run_episode, sha256_file
from swarm.vector import EnvPool
from swarm.curriculum import stage_for_step


def atomic_save(data,path):
    path=Path(path);tmp=path.with_suffix(path.suffix+".tmp")
    torch.save(data,tmp);os.replace(tmp,path)


def write_json(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False))


def append_json(path,data):
    with open(path,"a") as f:f.write(json.dumps(data,allow_nan=False)+"\n")


def source_manifest():
    root=Path(__file__).resolve().parent
    return {str(p.relative_to(root)):sha256_file(p) for p in sorted(root.rglob("*.py")) if not any(x in p.parts for x in (".venv","runs","__pycache__"))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo",choices=["ippo","mappo","mansac"],required=True)
    parser.add_argument("--config",default="configs/pilot.yaml")
    parser.add_argument("--seed",type=int,default=11)
    parser.add_argument("--run-dir",required=True)
    parser.add_argument("--steps",type=int)
    parser.add_argument("--num-envs",type=int)
    parser.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    config=load_config(args.config);c=config["train"]
    if args.steps is not None:c["total_steps"]=args.steps
    if args.num_envs is not None:c["num_envs"]=args.num_envs
    n=c.get("num_envs",1);budget=c["total_steps"]
    if n<1 or budget<n or budget%n:parser.error("steps must be a positive multiple of num-envs")
    if args.seed<0 or args.seed>999:parser.error("training seed must be in [0,999]")
    device=("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
    if device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA requested but unavailable; run scripts/preflight.py")
    torch.set_num_threads(c.get("torch_threads",1))
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    run=Path(args.run_dir)
    if run.exists() and any(run.iterdir()) and not args.resume:
        raise FileExistsError(f"{run} is not empty. Use a new run directory or --resume.")
    run.mkdir(parents=True,exist_ok=True)
    agent=make_algorithm(args.algo,c,device)
    replay=Replay(c.get("replay_capacity",100000),args.seed) if args.algo=="mansac" else None
    step,updates,best=0,0,-float("inf")
    episodes=np.zeros(n,dtype=np.int64);recent=[];elapsed_previous=0.
    manifest=source_manifest()
    if args.resume:
        saved=torch.load(run/"latest.pt",map_location=device,weights_only=False)
        if saved["algorithm"]!=args.algo or saved["seed"]!=args.seed:raise ValueError("Resume algorithm/seed mismatch")
        before=saved["config"];old_train=dict(before["train"]);new_train=dict(c)
        old_train.pop("total_steps",None);new_train.pop("total_steps",None)
        if before["env"]!=config["env"] or old_train!=new_train:raise ValueError("Resume config changed. Only total_steps may increase.")
        if saved["source_manifest"]!=manifest:raise ValueError("Source code changed: start a new run to preserve provenance.")
        if budget<saved["step"]:raise ValueError("Budget is below saved progress")
        agent.load_state_dict(saved["agent"])
        if replay:replay.load_state_dict(saved["replay"])
        step,updates,best=saved["step"],saved["updates"],saved["best"]
        # Simulator cannot be snapshotted exactly; abandon in-flight episodes explicitly.
        episodes=np.asarray(saved["episodes"])+1
        random.setstate(saved["rng"]["python"]);np.random.set_state(saved["rng"]["numpy"])
        torch.set_rng_state(saved["rng"]["torch"].cpu())
        if device=="cuda" and saved["rng"].get("cuda") is not None:torch.cuda.set_rng_state_all([x.cpu() for x in saved["rng"]["cuda"]])
        elapsed_previous=saved.get("elapsed_seconds",0.)
        for name in ("episodes.jsonl","updates.jsonl","validation.jsonl"):
            path=run/name
            if path.exists():
                lines=[line for line in path.read_text().splitlines() if json.loads(line)["step"]<=step]
                path.write_text("\n".join(lines)+("\n" if lines else ""))
        append_json(run/"resume_history.jsonl",{"step":step,"abandoned_inflight_episodes":n,"new_budget":budget})
    write_json(run/"config.json",config)
    write_json(run/"source_manifest.json",manifest)
    write_json(run/"runtime.json",dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,device=device,
        cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,seed=args.seed,algorithm=args.algo))
    if not (run/"packages.txt").exists():
        (run/"packages.txt").write_text(subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True))
    if step>=budget:print("Requested budget already completed.");return
    stop=[False]
    def stop_after_update(*_):
        stop[0]=True
        print("Stop requested: finishing the current rollout/update, then saving.",flush=True)
    signal.signal(signal.SIGTERM,stop_after_update);signal.signal(signal.SIGINT,stop_after_update)
    start=time.monotonic();pool=None
    initial_progress_step=step  # MAPPO_PROGRESS_V1
    def episode_seed(i):return 1_000_000_000+args.seed*1_000_000+i*100_000+int(episodes[i])

    def curriculum_at(step_value):
        return stage_for_step(
            step_value, c, config["env"]
        )
    def checkpoint(inference=False):
        value=dict(schema_version=2,algorithm=args.algo,config=config,seed=args.seed,step=step,updates=updates,best=best,
            agent=agent.state_dict(),source_manifest=manifest,elapsed_seconds=elapsed_previous+time.monotonic()-start)
        if not inference:
            value.update(episodes=episodes.tolist(),rng=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None))
            if replay:value["replay"]=replay.state_dict()
        return value
    last_save=step;last_eval=step
    try:
        pool=EnvPool(config["env"],n,c.get("parallel_envs",True))
        overrides, initial_stage = curriculum_at(step)

        obs = pool.reset(
            [episode_seed(i) for i in range(n)],
            overrides=overrides
        )

        worker_stages = [initial_stage] * n
        returns = np.zeros((n, 3))

        print(
            f"CURRICULUM initial stage={initial_stage}; "
            "validation uses full environment",
            flush=True
        )
        while step<budget and not stop[0]:
            rollout={k:[] for k in ("obs","raw","logprob","value","reward","next_value","terminated","ended","alive","next_alive")}
            steps_this_update=min(c.get("rollout_steps",256),(budget-step)//n)
            if replay:steps_this_update=min(c.get("sac_collect_steps",8),(budget-step)//n)
            for _ in range(steps_this_update):
                if replay and step<c.get("warmup_steps",2000):
                    action=np.random.uniform(-1,1,(n,3,4)).astype(np.float32);logprob=raw=None
                else:action,logprob,raw=agent.act(obs)
                alive=(obs[:,:,-1]>.5).astype(np.float32);action*=alive[:,:,None]
                next_obs,reward,term,trunc,metrics=pool.step(action)
                next_alive=(next_obs[:,:,-1]>.5).astype(np.float32)
                ended=np.maximum(term,trunc)
                if replay:
                    replay.add(obs=obs,action=action,reward=reward,next_obs=next_obs,terminated=term,alive=alive,next_alive=next_alive)
                else:
                    data=dict(obs=obs,raw=raw,logprob=logprob,value=agent.values(obs),reward=reward,
                        next_value=agent.values(next_obs),terminated=term,ended=ended,alive=alive,next_alive=next_alive)
                    for k in rollout:rollout[k].append(data[k])
                returns+=reward;step+=n
                obs=next_obs.copy()
                for i in range(n):
                    if ended[i]:
                        row=dict(
                            step=step,
                            worker=i,
                            episode_seed=episode_seed(i),
                            training_stage=worker_stages[i],
                            episode_return=float(
                                returns[i].mean()
                            ),
                            **metrics[i]
                        )
                        append_json(run/"episodes.jsonl",row);recent.append(row);recent=recent[-50:]
                        episodes[i]+=1
                        if episodes[i]>=100000:raise RuntimeError("Training seed block exhausted")
                        overrides, worker_stages[i] = (
                            curriculum_at(step)
                        )

                        obs[i] = pool.reset_one(
                            i,
                            episode_seed(i),
                            overrides=overrides
                        )

                        returns[i] = 0
            losses={}
            if replay:
                if step>=c.get("warmup_steps",2000) and replay.size>=c.get("batch_size",256):
                    for _ in range(c.get("sac_updates_per_collect",1)):
                        losses=agent.update(replay.sample(c.get("batch_size",256),device));updates+=1
            else:
                losses=agent.update({k:np.asarray(v) for k,v in rollout.items()});updates+=1
            elapsed=elapsed_previous+time.monotonic()-start
            row=dict(
                step=step,
                updates=updates,
                elapsed_seconds=elapsed,
                training_stage_at_step=curriculum_at(step)[1],
                steps_per_second=step/max(elapsed,1e-8),
                **losses
            )
            if recent:
                row.update(mean_return=float(np.mean([r["episode_return"] for r in recent])),
                    interception_rate=float(np.mean([r["interception_rate"] for r in recent])))
            append_json(run/"updates.jsonl",row)
            if step-last_eval>=c.get("eval_interval",10000) or step>=budget:
                validation=[run_episode(config["env"],agent,20_000+i)[0] for i in range(c.get("validation_episodes",5))]
                score=float(np.mean([m["weighted_protection_score"] for m in validation]))
                val=dict(step=step,validation_environment="full_original_3v3",weighted_protection_score=score,interception_rate=float(np.mean([m["interception_rate"] for m in validation])),
                    mean_return=float(np.mean([m["episode_return"] for m in validation])))
                stage_overrides, stage_name = curriculum_at(step)

                stage_env = dict(
                    config["env"], **stage_overrides
                )

                stage_results = [
                    run_episode(
                        stage_env,
                        agent,
                        40_000 + i
                    )[0]
                    for i in range(3)
                ]

                val.update(
                    training_stage=stage_name,
                    stage_num_attackers=stage_env[
                        "num_attackers"
                    ],
                    stage_interception_rate=float(
                        np.mean([
                            m["interception_rate"]
                            for m in stage_results
                        ])
                    )
                )

                append_json(run/"validation.jsonl",val)
                if score>=best:
                    best=score;atomic_save(checkpoint(True),run/"best.pt")
                last_eval=step
            if step-last_save>=c.get("save_interval",10000) or step>=budget or stop[0]:
                atomic_save(checkpoint(),run/"latest.pt");last_save=step
            if not replay or updates%10==0 or step>=budget:
                print(json.dumps(row),flush=True)
                wall=time.monotonic()-start
                speed=(step-initial_progress_step)/max(wall,1e-8)
                eta=(budget-step)/speed if speed>0 else 0
                def duration(seconds):
                    t=int(max(0,seconds))
                    return f"{t//3600:02d}:{t//60%60:02d}:{t%60:02d}"
                bars=int(30*step/budget)
                print(f"{args.algo.upper()} |{'#'*bars}{'-'*(30-bars)}| "
                      f"{100*step/budget:5.1f}% | {step:,}/{budget:,} steps | "
                      f"elapsed {duration(elapsed_previous+wall)} | "
                      f"ETA {duration(eta)} | {speed:.1f} steps/s",flush=True)

        atomic_save(checkpoint(),run/"latest.pt")
        status="completed" if step>=budget else "interrupted"
        write_json(run/"status.json",dict(status=status,step=step,budget=budget,best_validation_score=best if np.isfinite(best) else None))
        print(f"{status}: {run / 'latest.pt'}",flush=True)
    except BaseException as exc:
        write_json(run/"status.json",dict(status="failed",step=step,error=f"{type(exc).__name__}: {exc}",last_safe_checkpoint_step=last_save))
        # Keep the last successful checkpoint; do not overwrite it with unstable state.
        raise
    finally:
        if pool:pool.close()


if __name__=="__main__":main()
