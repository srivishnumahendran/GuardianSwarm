"""Regression tests and a short training/save/resume/load check, not a result run."""
from pathlib import Path
from datetime import datetime, timezone
import json
import subprocess
import sys
import uuid


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    import torch
    from swarm.evaluation import load_policy, run_episode
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Verification device: {device}; torch {torch.__version__}", flush=True)
    tests = ["tests/test_algorithms.py", "tests/test_environment.py", "tests/test_obstacle_features.py",
             "tests/test_shared_mappo.py", "tests/test_reward_v3.py"]
    subprocess.run([sys.executable, "-m", "pytest", "-q", *tests], cwd=root, check=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6]
    run = root / "runs" / "verification" / ("shared_v4_" + stamp)
    command = [sys.executable, "-u", "train.py", "--algo", "mappo", "--config",
               "configs/mappo_shared_team_v4.yaml", "--seed", "11", "--run-dir", str(run),
               "--device", device]
    subprocess.run(command + ["--steps", "256"], cwd=root, check=True)
    subprocess.run(command + ["--steps", "320", "--resume"], cwd=root, check=True)
    policy, checkpoint = load_policy(run / "latest.pt", device=device)
    assert checkpoint["step"] == 320
    assert checkpoint["agent"]["variant"] == "shared_team_v4"
    metrics, replay = run_episode(checkpoint["config"]["env"], policy, 20000, record=True)
    assert replay["frames"] and metrics["episode_length"] > 0
    result = dict(status="passed", device=device, step=checkpoint["step"],
                  checkpoint=str(run / "latest.pt"), evaluation=metrics,
                  note="Integration smoke test only; this does not establish learning performance.")
    (run / "verification.json").write_text(json.dumps(result, indent=2))
    print("\nV4 VERIFICATION PASSED", flush=True)
    print(f"Report: {run / 'verification.json'}", flush=True)


if __name__ == "__main__":
    main()
