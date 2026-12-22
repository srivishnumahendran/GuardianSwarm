"""Evaluate frozen checkpoints on matched, held-out scenario seeds."""
import argparse
import csv
import json
from pathlib import Path
import torch
from swarm.config import load_config, SCENARIOS
from swarm.evaluation import load_policy, run_episode, sha256_file
from swarm.visualization import replay_figure


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints",nargs="*",default=[])
    p.add_argument("--baselines",nargs="*",choices=["random","hover","pursuit"],default=["random","hover","pursuit"])
    p.add_argument("--config",default=None,help="Evaluation config; omit to use each checkpoint's own saved environment")
    p.add_argument("--scenarios",nargs="+",choices=list(SCENARIOS),default=["standard","fog","gusty","unseen_spawns","weave","target_switch","evasive"])
    p.add_argument("--episodes",type=int,default=100)
    p.add_argument("--seed-start",type=int,default=10000)
    p.add_argument("--out",required=True)
    p.add_argument("--video",action="store_true",help="Record first episode per policy/scenario as MP4")
    args=p.parse_args()
    if args.episodes<1 or args.seed_start<10000 or args.seed_start+args.episodes>20000:
        p.error("Use held-out test seeds in [10000,20000); validation uses [20000,30000).")
    torch.set_num_threads(1)
    out=Path(args.out)
    if out.exists() and any(out.iterdir()):raise FileExistsError("Use a new output folder; evaluation never overwrites results.")
    out.mkdir(parents=True,exist_ok=True)
    config=load_config(args.config) if args.config else None;policies=[];seen=set()
    for path in args.checkpoints:
        agent,saved=load_policy(path)
        if config is not None and saved["config"]["env"]!=config["env"]:
            raise ValueError(f"Checkpoint environment differs from --config: {path}")
        report=saved.get("compatibility") or {}
        if not report.get("ok",True):
            raise ValueError(f"Checkpoint is not compatible with this source tree: {path}. "+"; ".join(report.get("blocking",[])))
        label=Path(path).stem
        if label in seen:raise ValueError(f"Duplicate policy label: {label}")
        seen.add(label)
        policies.append((label,saved["algorithm"],saved["seed"],agent,sha256_file(path),saved["step"],saved["config"]["env"]))
    policies.extend((name,name,-1,name,"",0,config["env"] if config else {}) for name in args.baselines)
    if not policies:raise ValueError("No policies selected")
    manifest=dict(config=config,seed_start=args.seed_start,episodes=args.episodes,scenarios=args.scenarios,
        checkpoints=[str(Path(x).resolve()) for x in args.checkpoints],selection="checkpoint supplied by user; select on validation only")
    (out/"evaluation_manifest.json").write_text(json.dumps(manifest,indent=2))
    rows=[];csv_path=out/"episodes.csv"
    for label,algorithm,train_seed,agent,digest,steps,env_config in policies:
        for scenario in args.scenarios:
            scenario_config={**(config["env"] if config else env_config),**SCENARIOS[scenario]}
            for i in range(args.episodes):
                name=f"{label}_{scenario}"
                video=out/f"{name}.mp4" if args.video and i==0 else None
                metrics,replay=run_episode(scenario_config,agent,args.seed_start+i,record=i==0,video_path=video)
                row=dict(policy=label,algorithm=algorithm,training_seed=train_seed,training_steps=steps,scenario=scenario,checkpoint_sha256=digest,**metrics)
                rows.append(row)
                with open(csv_path,"a",newline="") as f:
                    w=csv.DictWriter(f,fieldnames=list(row))
                    if len(rows)==1:w.writeheader()
                    w.writerow(row)
                if i==0:
                    replay["policy"]=dict(name=label,training_seed=train_seed,training_steps=steps,checkpoint_sha256=digest)
                    (out/f"{name}.json").write_text(json.dumps(replay,allow_nan=False))
                    replay_figure(replay).write_html(out/f"{name}.html",include_plotlyjs=True,full_html=True,auto_play=False)
                print(f"{label} seed={train_seed} {scenario}: {i+1}/{args.episodes}, interception={metrics['interception_rate']:.2f}",flush=True)
    print(f"Saved {len(rows)} episode rows. Next: python analyze.py --input {csv_path}")


if __name__=="__main__":main()
