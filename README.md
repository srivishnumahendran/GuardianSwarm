<img src="web/public/favicon.svg" alt="GuardianSwarm logo" width="72">

# GuardianSwarm

**Multi-Agent Reinforcement Learning Research Studio**

Three simulated quadrotors learn to protect five sites from scripted intruders. GuardianSwarm shows how
they were trained and how well they do. You can replay full episodes in 3D, compare learning curves and
held-out results, inspect every checkpoint, and train small cooperative agents in the browser.

**Live demo:** pending deployment. The planned address is `https://16.178.65.23/guardianswarm/`; it is not live, and the final host may change (see [Deployment](#deployment)).

![Overview](docs/screenshots/overview-light.png)

> This is a simulation-only research project. It has no connection to physical aircraft and contains no
> targeting, weapon or flight-control integration. An "interception" means coming within 3 m of an intruder.

## Contents

[Features](#features) · [Results](#results) · [Architecture](#architecture) · [Methodology](#methodology) ·
[Run it](#run-it-locally) · [Tests](#tests) · [Deployment](#deployment) · [Security](#security) ·
[Limitations](#limitations) · [Licence](#licence-and-publication)

## Features

| Area | What you can do |
|---|---|
| **Replay** | Watch any of 12 controllers in 4 scenarios in 3D: play, pause, scrub, change speed, orbit, top view, follow an agent, toggle trails, sensor ranges and labels. Telemetry charts share the replay clock. Compare two policies on the same seed, jump between events, bookmark moments, copy a link to an exact moment, and export a PNG, CSV or JSON. Without WebGL it falls back to a plan view. |
| **Training** | Six recorded training runs: validation, episode and optimisation curves with zoom, smoothing and a table view, plus the full configuration with differences highlighted. Each run's logs download as CSV. |
| **Evaluation** | Nine policies and three scripted baselines on the same 15 unseen episodes per scenario, with 95% intervals, a policy-by-scenario matrix and every episode as CSV. |
| **Models** | All 20 packaged checkpoints with their architecture, parameter count, selection rule, training run and SHA-256. Weights are not downloadable. |
| **Learning lab** | Ten short lessons with interactive figures. A cooperative grid world where you swap who decides (scripted rules or small trained networks), live tabular Q-learning in a web worker, and a small experiment comparing IPPO, MAPPO, behavioural cloning and DAgger over three seeds. |
| **Methodology** | Environment, observations, reward, test protocol, known limits and file hashes. |

Every figure carries a label: **Recorded** (from the original logs), **Simulated** (generated for the studio from
the original weights or the lab), or **Illustrative** (computed from a formula to explain an idea).

**What is recorded, what runs live, what runs offline:**

- **Replays, training curves and evaluation results are recorded.** The drone episodes were simulated offline in
  the research environment and saved; the app plays them back. No drone policy runs in the app, and no flight
  simulation runs on the server or in the browser.
- **The learning lab runs live in your browser.** It is a separate, small grid task: its scripted rules, small
  networks and Q-learning run on your device. It is not the drone simulation.
- **Offline research evaluation** (re-running the saved policies, the reproduction check) needs the research
  image, the weights and about an hour of CPU time. It is not part of the app; see [Run it](#run-it-locally).

<table><tr>
<td><img src="docs/screenshots/replay-dark.png" alt="Replay studio in the dark theme"></td>
<td><img src="docs/screenshots/evaluation-light.png" alt="Evaluation matrix"></td>
</tr><tr>
<td><img src="docs/screenshots/lab-light.png" alt="Learning lab playground"></td>
<td><img src="docs/screenshots/mobile-dark.png" alt="Replay on a phone" width="260"></td>
</tr></table>

## Results

Weighted protection on 15 held-out episodes per cell (the share of the five sites' value that was not
breached), with a 95% normal-approximation interval over episodes. A cell of 0% ± 0 means every episode scored
zero, where this interval says nothing. All 720 episodes are in the app as CSV.

| Controller | Standard | Fog | Unseen starts | Evasive |
|---|---:|---:|---:|---:|
| IPPO v1, best of 250k | 1% ± 3 | 0% ± 0 | 0% ± 0 | 1% ± 3 |
| IPPO v2, end of 250k | 0% ± 0 | 14% ± 12 | 4% ± 9 | 4% ± 5 |
| IPPO v3, warm start, 12k | 27% ± 13 | 38% ± 14 | 14% ± 12 | 34% ± 13 |
| MAPPO v1, best of 250k | 7% ± 10 | 2% ± 4 | 6% ± 6 | 7% ± 7 |
| MAPPO v2, end of 250k | 10% ± 9 | 2% ± 4 | 0% ± 0 | 4% ± 5 |
| MAPPO v3, warm start, 12k | 34% ± 17 | 41% ± 14 | 17% ± 12 | 20% ± 14 |
| MANSAC v1, best of 250k | 0% ± 0 | 4% ± 5 | 3% ± 5 | 0% ± 0 |
| MANSAC v2, end of 250k | 0% ± 0 | 6% ± 7 | 5% ± 9 | 2% ± 4 |
| MANSAC v3, warm start, 12k | 0% ± 0 | 0% ± 0 | 0% ± 0 | 0% ± 0 |
| Rule-based pursuit (baseline) | 86% ± 12 | 62% ± 14 | 75% ± 14 | 84% ± 14 |
| Hover in place (baseline) | 13% ± 10 | 8% ± 7 | 0% ± 0 | 9% ± 10 |
| Random actions (baseline) | 0% ± 0 | 0% ± 0 | 0% ± 0 | 0% ± 0 |

**What this shows**

- **The scripted pursuit rule beats every learned policy in every scenario**, by a wide margin.
- **Seven of the nine learned policies score below hovering in place** in the standard scenario.
- **The two best learned policies are the 12k warm-start runs.** They began as copies of an actor trained to
  imitate the pursuit rule (behavioural cloning, then DAgger), so part of what they do is imitation.
- **The 250k runs barely learned the full task.** For IPPO and MANSAC 250k the safety filter changed about half of
  all defender decisions.
- One training seed per recipe and 15 test episodes per cell: the ranking between algorithms is not established.

**Reproduction.** Archived test episodes of the 12k policies were re-run with the packaged weights: 14 of 16
gave the same interceptions and score. The 12k policies trained in an earlier simulator revision, which may explain
the other two. Re-running the checkpoint-selection episodes of the 250k policies reproduced MAPPO's score exactly
(0.133). IPPO's came out 0.133 against a recorded 0.161: the same code, but the recorded score was measured on a
GPU and the re-run on a CPU, the likely (unproven) cause. Details: [EVIDENCE.md](EVIDENCE.md).

**Earlier hybrid results.** An earlier evaluation reported 69 of 90 intruders intercepted (77%). That controller
handed over to the scripted pursuit rule whenever the network stalled, so it measures the fallback, not learning.
The same 250k networks alone score near zero above.


## Architecture

```mermaid
flowchart LR
  subgraph research["Research (offline, Docker image guardianswarm-research)"]
    sim["PyFlyt + PyBullet simulator<br/>swarm/"] --> train["train.py<br/>IPPO · MAPPO · MANSAC"]
    train --> logs["runs/ logs"] & ckpt["checkpoints/*.pt<br/>(hash-checked)"]
    ckpt --> roll["pipeline/rollouts.py<br/>720 held-out episodes"]
    sim --> roll
    lab["lab/<br/>grid world + small networks"]
    logs & roll & lab --> build["pipeline/build_data.py"]
  end
  build --> data["data/studio/<br/>JSON + CSV, ~2 MB"]
  subgraph image["Production image guardianswarm (218 MB)"]
    api["FastAPI, read-only<br/>server/app.py"]
    spa["React + three.js<br/>web/dist"]
  end
  data --> api
  browser(("Browser")) -->|"/guardianswarm/"| caddy["Caddy (shared, HTTPS)"] --> api
  api --> spa
```

The original project was a Streamlit app that ran the simulator and PyTorch in the web process. The studio
separates the two:

- **Research** code runs offline in its own image. It produces fixed data files.
- The **public app** only reads those files. It has no PyTorch, no simulator, no weights and no write path.
  A visitor cannot start a simulation, load a file or run code on the server. Everything interactive (3D,
  charts, the lab's networks and Q-learning) runs in the browser.

The Streamlit app (`app.py`) is kept for local research use and is not deployed.

| Layer | Technology |
|---|---|
| Web | React 19, TypeScript, Vite, Tailwind CSS 4, three.js with React Three Fiber, React Router |
| API | Python 3.12, FastAPI, Pydantic, Uvicorn |
| Research | PyTorch, PyFlyt, PyBullet, PettingZoo, NumPy |
| Tests | pytest, Vitest, Testing Library, Playwright, axe-core |
| Delivery | Docker (multi-stage, non-root, read-only), Docker Compose, Caddy, GitHub Actions (hosting not yet chosen) |

## Methodology

- **Task.** Three defenders, one to three intruders and five valued sites, in a 160 × 160 × 50 m city with
  twelve buildings and random weather. Each defender sees 86 numbers about itself, other drones within sensor
  range, the sites, the wind and nearby obstacles. It outputs four velocity and yaw commands 20 times a second.
- **Algorithms.** IPPO (independent PPO), MAPPO (shared actor, centralised critic) and MANSAC (multi-agent
  soft actor-critic, twin Q critics). See [docs/ALGORITHMS.md](docs/ALGORITHMS.md).
- **Training.** A 250,000-step curriculum (one, two, then three intruders) for each algorithm, and a shorter
  12,000-step recipe that starts from a DAgger-trained actor. One training seed per recipe.
- **Selection.** Validation episodes every 10,240 or 3,072 steps. The best weighted-protection score picks the
  "best" checkpoint.
- **Held-out testing for the studio.** All 12 controllers replayed the same 15 held-out seeds (10,000 to 10,014) in four
  scenarios: 720 episodes. Each policy's weights were hash-checked before loading, and learned policies took
  their mean action. The baselines used the same environment settings, including the safety filter.
- Full detail: [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md), [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md),
  [EVIDENCE.md](EVIDENCE.md).

## Run it locally

**Docker** (any OS, nothing else to install):

```bash
docker compose up --build
# http://127.0.0.1:8600/guardianswarm/
```

**Development** (Node 24 and Python 3.12):

```bash
python3 -m venv .venv && .venv/bin/pip install --require-hashes -r requirements-server.lock.txt
GS_BASE_PATH= .venv/bin/uvicorn server.app:app --port 8600 &   # API at the site root
cd web && npm ci && npm run dev                                # http://localhost:5173, proxies /api
```

**Research** (simulator, training and the original test suite, Linux image):

```bash
docker build -f docker/research.Dockerfile -t guardianswarm-research:local .
docker run --rm -v "$PWD:/work" guardianswarm-research:local python -m pytest -q tests
# Re-create the studio data. Needs the checkpoints, which are not in Git; takes about an hour on 6 cores.
docker run --rm -v "$PWD:/work" guardianswarm-research:local python -m pipeline.rollouts --workers 6
python3 -m pipeline.build_data
```

PyBullet 3.2.7 does not build on current macOS, so the simulator runs only in the Linux image.

## Tests

| Suite | Command | Covers |
|---|---|---|
| Research | `pytest tests` (research image) | Simulator rules, the three algorithms, checkpoint compatibility, the Streamlit app |
| API and data | `pytest tests_studio` | Every endpoint at the root and at the subpath, limits, headers, path traversal; published data matches the original logs, indexes and hashes; no private text in the data; the lab environment matches its fixtures |
| Web units | `cd web && npm test` | The TypeScript lab environment matches the Python one step for step; Q-learning improves; replay timing, CSV export, charts, error states |
| Browser | `cd web && npm run e2e` | Every page in light and dark themes, on desktop and phone: no errors, no horizontal scroll, no axe WCAG 2.2 AA violations. Replay playback and sync, comparison, deep links, exports, bookmarks, the no-WebGL fallback, analytics, the registry and live training |
| Container | `bash scripts/verify_docker.sh` | Non-root, read-only, no weights or research packages, subpath-only routing, 404s, 405s, headers, restart, health check |
| Resources | `python3 scripts/measure_container.py guardianswarm:<tag>` | Start-up time, idle and peak memory, throughput and latency under load |

Continuous integration runs all of them on every push. The weights are not in the repository, so CI leaves out
the tests that need them (`tests/test_checkpoints.py` and the weight-hash checks) and says so; they run locally
wherever the weights are present.

## Deployment

**Status: deferred.** GuardianSwarm is not deployed. Hosting will be decided together with other projects once
their resource needs are measured ([docs/RESOURCE_REQUIREMENTS.md](docs/RESOURCE_REQUIREMENTS.md)).

The package is ready for a shared host: one read-only container behind an existing Caddy proxy, at the path
`/guardianswarm/`, as its own Compose project with no published port and no secrets. The route and the proxy
were rehearsed locally against a copy of the shared proxy configuration. Release, rollback and monitoring steps
are in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Security

- Read-only API with a fixed set of names: no uploads, no request bodies, no code execution, no model loading,
  no file paths from the client. Unknown names and traversal attempts are 404.
- Rate limit per client (240 API requests a minute), request size limits, generic error messages.
- Strict Content-Security-Policy (`script-src 'self'`), `frame-ancestors 'none'`, `nosniff`, no server header.
- Container runs as a non-root user with a read-only filesystem, no Linux capabilities, `no-new-privileges`, and
  limits of 160 MB of memory, half a CPU and 64 processes.
- Dependencies are pinned with hashes. `npm audit` and `pip-audit` run in CI.
- Research tools hash-check each checkpoint, scan its pickle for code-executing imports, then load it with PyTorch's
  restricted unpickler (`weights_only=True`). Only trusted weights should be loaded, in the research container. The
  public app never loads one.

## Limitations

- **One training seed per recipe.** Rankings between algorithms may be luck.
- **Short training.** 250,000 steps is little for this task. All learned policies are weak.
- **Not a controlled comparison.** The 250k and 12k recipes differ in budget, reward shaping, starting
  weights and simulator revision. The 12k runs trained in an earlier simulator revision that was not kept.
  Only their observation code is confirmed unchanged.
- **15 test episodes per cell.** The intervals are wide.
- **The safety filter** is active for every controller, so results describe each policy together with the filter.
- **Earlier "hybrid" results** (69 of 90 interceptions) came mostly from a scripted fallback, not from learning.
  The studio labels them as such.
- Sensing is simplified: rain and fog shorten range, and buildings do not block sight.

Ideas for further work are in [LEARNING_BACKLOG.md](LEARNING_BACKLOG.md).

## Licence and publication

**All rights reserved, pending agreement between the original contributors.** The research (simulator,
algorithms, logs and weights) was developed jointly. It must not be redistributed until every contributor
has agreed. See [docs/PUBLICATION.md](docs/PUBLICATION.md). Third-party components keep their own licences.
