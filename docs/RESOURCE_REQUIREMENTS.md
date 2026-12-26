# Resource requirements

What GuardianSwarm needs to run, measured on the release image and kept separate from what its research
needs. Every figure is labelled **measured**, **estimated** or **unavailable**. The raw output is in
[benchmarks/](benchmarks/).

| | |
|---|---|
| Release image | `guardianswarm:d6cb92bc2e16`, `sha256:a6960fc926fcee494faec2aadc098f9c71f265e8f66762374e1b5929075a9f67`, built from commit `d6cb92b` |
| Measured on | 2026-12-22 |
| Machine | MacBook Pro, Intel Core i9-8950HK (6 cores, 12 threads), 32 GB, macOS 15.7 |
| Docker | Docker Desktop 29.10.1, LinuxKit VM with 12 vCPU and 7.75 GiB, `linux/amd64` |
| Container limits during tests | 160 MiB memory, 0.5 CPU, 64 processes, read-only root, no capabilities |
| Status | Built and verified. **Not deployed:** deployment is deferred by the owner. |

**These are Mac Docker measurements, not server benchmarks.** The load generator ran on the same machine as the
container, and a cloud vCPU, especially a burstable one, may be slower than a core of this laptop. Nothing was
measured on, or sent to, any server.

## Summary

| Need | Public app | Offline research |
|---|---|---|
| Image | 218 MB (measured) | 3.68 GB research image (measured) |
| Memory | 38 MiB idle, 52 MiB peak (measured) | about 800 MiB per evaluation worker (measured) |
| CPU | 0.2–0.3% idle; uses its whole 0.5 CPU limit under load (measured) | one core per worker (measured) |
| GPU | None | Optional. Training used T4 and L4 GPUs; whether one is needed is unverified |
| Persistent storage | None. No volume, nothing written | 2.8 MB results per full evaluation; 19 MB of weights |
| Models loaded | **None.** The public app does not load any policy | Ten policy checkpoints, 14 MB plus 5.3 MB archived |
| External APIs | None. No fonts, CDNs or analytics; CSP is `'self'` only | None |
| Background services | None. One uvicorn process, one worker | None |

**GuardianSwarm can run as a lightweight app without its research environment.** The production image
contains no PyTorch, simulator, weights or training code; `verify_docker.sh` checks that on every build. It
serves recorded results that were computed offline.

## 1. Public application runtime

One FastAPI process (uvicorn, one worker, Python 3.12) serves the built React app and about 2.8 MB of
recorded data. Everything is loaded into memory at start-up and served read-only. There are no uploads, no
jobs and no per-visitor state on the server.

### Measured, release image

From `scripts/measure_container.py`. Each run starts a fresh container, waits 5 s, samples idle use, then runs
clients that send requests back to back, with no pause, for 30 s. The request mix covers every page's data:
the page itself, evaluation, models, a training run, the replay list, one replay, the environment, the lab, the
lab policies, the reproduction check, and two CSV exports (one of them 416 KB compressed).

| Clients | Start-up | Idle memory | Peak memory | Peak CPU | Requests/s | Latency p50 / p95 / p99 | Errors |
|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 2.8 s | 38.7 MiB | 51.2 MiB | 56% | 203 | 4 / 11 / 26 ms | 0 |
| 16 | 3.3 s | 38.4 MiB | 51.5 MiB | 54% | 196 | 84 / 174 / 197 ms | 0 |
| 64 | 2.8 s | 38.5 MiB | 51.5 MiB | 58% | 149 served | 299 / 603 / 697 ms | 2,227 HTTP 503 (see below) |

The previous build (`90ce7a1`, same server and data, slightly different web bundle) measured 207–228 requests a
second with a 53.3 MiB peak; the spread between the two is normal run-to-run variation on this laptop.

- Memory is whole-container memory from `docker stats`. It is nowhere near the 160 MiB limit. It stayed under
  41 MiB after each load, with no restarts and no out-of-memory kills.
- CPU is the bottleneck. Every run used the full 0.5 CPU limit (shown above 50% because of how `docker stats`
  samples), so throughput stays about the same whatever the client count, and latency grows with the queue.
- **At 64 clients the server sheds load on purpose.** Uvicorn is started with `--limit-concurrency 64`; every
  error was an HTTP 503 from that limit (an earlier build also showed some dropped connections at this level).
  The server refuses work instead of running out of memory or crashing. 64 clients sending without pause is far
  beyond normal traffic.
- Start-up to ready is 2.8–3.5 s here (both builds), which starts the container with the
  same limits.
- Behind Caddy, rate limiting is 240 API requests a minute per visitor; the load tests turn it off.

### Visitors (estimated)

A page visit makes 9 to 18 requests in total (measured in the browser, below). Static files are cached for a
long time, so return visits and moves between pages make fewer requests. If a visitor opens a page about every
20 s, each visitor sends at most about 1 request a second. At the measured 196–228 requests a second on half a CPU,
that is roughly **150–200 active visitors at once** before responses slow noticeably. This is an estimate: it
assumes the visit pattern above, a cloud vCPU about as fast as this laptop's, and TLS handled by Caddy, whose
cost is not included.

## 2. Recorded replay and analytics

These are part of the public app above and do not need a separate service. Replays, training curves, the
evaluation, the model registry and the exports are precomputed JSON and CSV files held in memory. **Watching
a replay is file playback in the browser; no policy runs and no physics is simulated.** These figures do not
describe live inference or simulation.

### Browser (measured)

From `web/e2e/measure-browser.mjs` against the release container: headless Chromium 161, 1440×900, software
WebGL (SwiftShader). Sizes are transferred bytes, compressed where the server compresses.

| Page | Requests | Transferred | JS heap | Loaded |
|---|---:|---:|---:|---:|
| Overview (3D) | 16 | 432 KB | 10 MiB | 1.6 s |
| Replay (3D) | 18 | 438 KB | 15 MiB | 1.1 s |
| Training analytics | 16 | 226 KB | 5 MiB | 1.0 s |
| Evaluation | 10 | 163 KB | 3 MiB | 1.0 s |
| Models | 9 | 177 KB | 3 MiB | 1.0 s |
| Lab, play | 13 | 217 KB | 3 MiB | 1.0 s |
| Methodology | 13 | 174 KB | 3 MiB | 1.0 s |

- The 3D replay ran at 6–9 frames a second (three runs) with **software** rendering. That is a worst case: a real GPU, even
  an integrated one, is expected to reach the display rate (estimated, not measured).
- The 3D view needs WebGL. Without it the page shows a message, and the plan view, timeline, telemetry and
  exports still work (covered by an end-to-end test).
- Load times are local, without network latency.

## 3. Live educational simulation

The lab's grid task runs **in the browser**, in TypeScript. The server only sends the recorded results of the
lab's offline training (about 3 MiB of JS heap in the browser, from the table above). It adds no server load
beyond the page's files. There is no server-side simulation in the public app.

## 4. Offline research evaluation

This runs in the separate research image (`docker/research.Dockerfile`, 3.68 GB with PyTorch on CPU and the
PyBullet simulator), on a trusted machine, never in the public app. It unpickles checkpoints (with PyTorch's restricted
unpickler), so it must stay isolated (see [DEPLOYMENT.md](DEPLOYMENT.md#models-and-research-artifacts)).

| Measured | Value |
|---|---|
| Full held-out evaluation | 720 episodes (12 policies, 4 scenarios, 15 seeds), 144 shards, **3,803 s with 6 workers** |
| One worker, one CPU | 3 episodes in 36 s (about 12 s an episode); peak **802 MiB** |
| Output | 2.8 MB (episode records and 72 replays) |
| GPU | Not used |

A full evaluation therefore needs about 6 cores and 5 GiB for an hour, or proportionally longer with fewer
workers (estimated from the two rows above). Temporary storage is the output directory; nothing else is
written.

## 5. Model training

**Not re-measured.** No training was run for this release. From the original training logs:

| Run | Hardware | Wall-clock time | Environment steps a second |
|---|---|---:|---:|
| IPPO 250k | Tesla T4, PyTorch 2.8 | 2.6 h | 27 |
| MAPPO 250k | Tesla T4, PyTorch 2.8 | 1.5 h | 48 |
| MANSAC 250k | NVIDIA L4, PyTorch 2.10 | 1.4 h | 51 |
| 12k runs (three) | T4 or L4 | 5–10 min each | 20–38 |

Throughput is low for a GPU, which suggests the CPU-bound physics simulator, not the networks, limits
training. A GPU is therefore **optional, and its benefit is unverified**. Training memory was not recorded
(**unavailable**). The hardware differs between runs, so the times are not comparable with each other.

## Recommended allocation for the public app

| | Memory limit | CPU | Disk | Basis |
|---|---|---|---|---|
| **Minimum** | 96 MiB | 0.25 CPU | 0.5 GB | Measured peak 52–53 MiB plus about 80% headroom. Throughput at 0.25 CPU is estimated at about half of the measured rate, which is still above 50 visitors at once (estimated) |
| **Comfortable** (shipped in `deploy/shared-host/compose.yaml`) | 160 MiB | 0.5 CPU | 1 GB | Peak uses 33% of the memory limit. Measured above |

- **Disk:** the image is 218 MB. Keeping the previous image for rollback doubles that. Logs are capped at
  15 MB (3 files of 5 MB). The 8 MB tmpfs is in memory. No volume is needed.
- **Headroom:** the memory figures already include more than 25% free at measured peak, as the shared
  hosting plan asks. On a burstable host, CPU credits matter more than memory for this app.
- **Health:** `GET /guardianswarm/api/health` (version, revision, uptime) and `GET /guardianswarm/api/ready`
  (200 once data is loaded). The Docker health check uses `ready`.
- **Route:** `/guardianswarm/`, planned. Nothing is deployed.

These are for GuardianSwarm alone. A combined server size depends on the other projects' measurements and is
not recommended here.

## Limitations

- Mac Docker Desktop, not the target server. CPU speed, burst behaviour and TLS cost on a server are unknown.
- The load generator shared the machine with the container. That understates throughput a little, but the
  0.5 CPU limit, not the host, was the bottleneck.
- `docker stats` samples about every 2 s, so a short spike between samples could be missed.
- Visitor numbers are estimates from request counts, not measurements of real people.
- Browser figures come from one headless browser with software WebGL. Real devices vary.
- Training memory and time on current hardware are not measured.

## Evidence

- [benchmarks/container-1-clients.json](benchmarks/container-1-clients.json),
  [benchmarks/container-16-clients.json](benchmarks/container-16-clients.json),
  [benchmarks/container-64-clients.json](benchmarks/container-64-clients.json): public app under load.
- [benchmarks/browser.json](benchmarks/browser.json): browser side.
- [benchmarks/verify-docker.txt](benchmarks/verify-docker.txt): the 15 release checks.
- [benchmarks/proxy-rehearsal.txt](benchmarks/proxy-rehearsal.txt): local Caddy rehearsal.
- [benchmarks/offline-evaluation.txt](benchmarks/offline-evaluation.txt): research evaluation sample.
- `runs/*/runtime.json` and `runs/*/updates.jsonl`: training hardware and times.
