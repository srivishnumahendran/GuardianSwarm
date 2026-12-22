"""Sequential experiment orchestration, with separate spawned rollout workers."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=["smoke","pilot","main"],default="smoke")
    p.add_argument("--algos",nargs="+",choices=["ippo","mappo","mansac"],default=["ippo","mappo","mansac"])
    p.add_argument("--seeds",nargs="+",type=int)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args();root=Path(__file__).resolve().parents[1]
    seeds=a.seeds or ([11,22,33] if a.stage=="main" else [11])
    for algorithm in a.algos:
        for seed in seeds:
            run=root/"runs"/a.stage/algorithm/f"seed_{seed}"
            command=[sys.executable,"train.py","--algo",algorithm,"--config",f"configs/{a.stage}.yaml","--seed",str(seed),"--run-dir",str(run),"--device",a.device]
            if a.resume and (run/"latest.pt").exists():command.append("--resume")
            print(" ".join(command),flush=True)
            if not a.dry_run:subprocess.run(command,cwd=root,check=True)


if __name__=="__main__":main()
