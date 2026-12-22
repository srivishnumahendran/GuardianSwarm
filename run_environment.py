"""Compatibility entry point: generate an offline simulation replay."""
import argparse
import json
from pathlib import Path
from swarm.config import load_config, SCENARIOS
from swarm.evaluation import load_policy,run_episode
from swarm.visualization import replay_figure


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint")
    p.add_argument("--policy",choices=["pursuit","random","hover"],default="pursuit")
    p.add_argument("--scenario",choices=list(SCENARIOS),default="standard")
    p.add_argument("--seed",type=int,default=10000)
    p.add_argument("--out",default="results/demo")
    p.add_argument("--video",action="store_true")
    a=p.parse_args();config=load_config("configs/main.yaml")["env"];policy=a.policy;name=a.policy
    if a.checkpoint:
        policy,saved=load_policy(a.checkpoint);config=saved["config"]["env"];name=saved["algorithm"]
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if (out/"replay.json").exists():raise FileExistsError("Choose a new --out directory")
    m,r=run_episode({**config,**SCENARIOS[a.scenario]},policy,a.seed,record=True,video_path=out/"episode.mp4" if a.video else None)
    r["policy"]={"name":name}
    (out/"replay.json").write_text(json.dumps(r));replay_figure(r).write_html(out/"replay.html",include_plotlyjs=True,auto_play=False)
    print(json.dumps(m,indent=2));print(out/"replay.html")


if __name__=="__main__":main()
