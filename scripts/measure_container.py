"""Measure the production container: start-up time, idle and peak memory and CPU, and latency under load.

    python3 scripts/measure_container.py guardianswarm:<tag> [--seconds 30] [--clients 16]

Runs a throwaway container with the production limits on a local port, so it never touches a live server.
The load mixes the requests a page visit makes. It runs about a minute.
"""
import argparse
import json
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request

PORT, NAME = 8633, "guardianswarm-measure"
PATHS = ["/", "/api/evaluation", "/api/models", "/api/runs/ippo-250k", "/api/replays", "/api/environment", "/api/lab",
         "/api/lab_policies", "/api/reproduction", "/api/export/evaluation.csv", "/api/export/mansac-250k.updates.csv"]


def docker(*args):
    return subprocess.run(["docker", *args], check=True, capture_output=True, text=True).stdout.strip()


def stats():
    raw = json.loads(docker("stats", "--no-stream", "--format", "{{json .}}", NAME))
    mem = raw["MemUsage"].split("/")[0].strip()
    mib = float(mem[:-3]) * {"KiB": 1 / 1024, "MiB": 1, "GiB": 1024}[mem[-3:]]
    return mib, float(raw["CPUPerc"].rstrip("%"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("--seconds", type=int, default=30)
    p.add_argument("--clients", type=int, default=16)
    a = p.parse_args()
    base = f"http://127.0.0.1:{PORT}/guardianswarm"
    subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)
    began = time.monotonic()
    docker("run", "-d", "--name", NAME, "-p", f"127.0.0.1:{PORT}:8600", "-e", "GS_RATE_PER_MINUTE=10000000", "--read-only",
           "--tmpfs", "/tmp:size=8m", "--cap-drop", "ALL", "--memory", "160m", "--cpus", "0.5", "--pids-limit", "64", a.image)
    try:
        while True:
            try:
                urllib.request.urlopen(base + "/api/ready", timeout=1)
                break
            except (urllib.error.URLError, ConnectionError):
                time.sleep(0.05)
        startup = time.monotonic() - began
        replay = json.load(urllib.request.urlopen(base + "/api/replays"))[0]["id"]
        paths = PATHS + [f"/api/replays/{replay}"]
        time.sleep(5)
        idle = [stats() for _ in range(3)]
        latencies, errors, stop = [], {}, time.monotonic() + a.seconds

        def client(k):
            i = k
            while time.monotonic() < stop:
                url = base + paths[i % len(paths)]
                i += 1
                t = time.monotonic()
                try:
                    with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept-Encoding": "gzip"}), timeout=10) as r:
                        r.read()
                    latencies.append(time.monotonic() - t)
                except Exception as e:  # noqa: BLE001 - every failure is counted by kind
                    kind = f"HTTP {e.code}" if isinstance(e, urllib.error.HTTPError) else type(getattr(e, "reason", e)).__name__
                    errors[kind] = errors.get(kind, 0) + 1

        threads = [threading.Thread(target=client, args=(k,)) for k in range(a.clients)]
        for t in threads:
            t.start()
        peak = []
        while any(t.is_alive() for t in threads):
            peak.append(stats())
        for t in threads:
            t.join()
        after = stats()
        q = statistics.quantiles(latencies, n=100)
        print(json.dumps(dict(
            image=a.image, image_mb=round(int(docker("image", "inspect", a.image, "--format", "{{.Size}}")) / 1e6),
            limits="160 MiB, 0.5 CPU", startup_seconds=round(startup, 2),
            idle_mib=round(max(m for m, _ in idle), 1), idle_cpu_percent=round(max(c for _, c in idle), 1),
            load_clients=a.clients, load_seconds=a.seconds, requests=len(latencies), errors=sum(errors.values()), error_kinds=errors,
            requests_per_second=round(len(latencies) / a.seconds, 1),
            latency_ms=dict(p50=round(q[49] * 1000), p95=round(q[94] * 1000), p99=round(q[98] * 1000)),
            peak_mib=round(max(m for m, _ in peak), 1), peak_cpu_percent=round(max(c for _, c in peak), 1),
            mib_after_load=round(after[0], 1), restarts=int(docker("inspect", "-f", "{{.RestartCount}}", NAME)),
            oom_killed=docker("inspect", "-f", "{{.State.OOMKilled}}", NAME) == "true"), indent=1))
    finally:
        subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)


if __name__ == "__main__":
    main()
