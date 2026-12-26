# Coverage

How the studio's requirements map to the code. Status: **Done**, **Partial** (what is missing is stated) or **Not done** (with the reason).

## Product

| Requirement | Status | Where |
|---|---|---|
| Professional identity, no course or institution wording | Done | README, docs, app. `tests_studio/test_data.py` scans published data |
| Original package preserved privately | Done | `private/original-2026-12-21.tar.gz` (+ `.sha256`), ignored by Git and Docker |
| Light and dark themes, follows the system | Done | `web/src/theme.css`, `web/public/theme.js` |
| Original logo and favicon | Done | `web/src/components/Logo.tsx`, `web/public/favicon.svg` |
| Loading, empty and error states with retry | Done | `web/src/components/ui.tsx` (`Load`, `Failure`, `Boundary`), e2e "failed request" test |
| Recorded / simulated / illustrative labels | Done | `SourceTag`, Methodology "Three kinds of data" |
| Accessible: keyboard, screen-reader names, WCAG 2.2 AA (axe) | Done | e2e `pages.spec.ts` runs axe on every page, both themes, desktop and phone |
| Responsive to phone width | Done | e2e checks no horizontal scroll at 390 px |

## Replay

| Requirement | Status | Where |
|---|---|---|
| 3D view; play, pause, restart, scrub, speed | Done | `pages/Replay.tsx`, `components/Scene.tsx`, `lib/clock.ts` |
| Fullscreen, orbit, top view, zoom, pan, follow an agent | Done | Scene camera modes, OrbitControls |
| Agent selection, trails, layers, event markers | Done | Layers menu, Agents table, timeline markers, Events list |
| Charts synchronised with the 3D view | Done | One clock; charts seek it. e2e "clicking the chart" test |
| Episode summary and metadata | Done | `Summary` (outcomes, hash of the weights, sensor range, recording rate) |
| Export | Done | PNG screenshot, telemetry CSV, replay JSON, link to a moment |
| Side-by-side comparison on one seed | Done | "Compare with". e2e test |
| Works without WebGL | Done | `components/PlanView.tsx`. e2e test |

## Analytics, evaluation, models

| Requirement | Status | Where |
|---|---|---|
| Training curves from original logs, run selection, smoothing, zoom, table view | Done | `pages/Analytics.tsx`, `components/LineChart.tsx` |
| Configuration comparison | Done | `ConfigTable`, differences highlighted |
| Held-out evaluation with baselines and intervals | Done | `pages/Evaluation.tsx`, `pipeline/rollouts.py` |
| Earlier recorded evaluations, hybrid results labelled | Done | Evaluation "Earlier recorded evaluations" |
| Model registry without public weights or uploads | Done | `pages/Models.tsx`. e2e checks no `.pt` links |
| CSV downloads | Done | `/api/export/*.csv` |

## Learning lab

| Requirement | Status | Where |
|---|---|---|
| Core concepts with interactive figures | Done | `lab/Concepts.tsx`: ten sections covering rewards and discounting, observations and actions, exploration, actor and critic, advantage, PPO clipping, non-stationarity, credit assignment, IPPO, MAPPO and centralised training, SAC and entropy, behavioural cloning, DAgger, and train/validation/test with selection bias and seeds |
| Neutral cooperative playground | Done | Grid world `lab/commons.py` and its TypeScript port |
| Real training with a strict budget | Done | Live Q-learning in a web worker (seconds). Offline experiment: 4 methods × 3 seeds, 249,856 steps per RL run, about 2 minutes each on one CPU core |

## Engineering

| Requirement | Status | Where |
|---|---|---|
| Reproducible Linux environment | Done | `docker/research.Dockerfile` (CPU PyTorch 2.8.0 pinned) |
| Research and production dependencies separated | Done | `requirements.txt` vs `requirements-server.lock.txt` (hashed) |
| FastAPI + Pydantic read-only API | Done | `server/app.py` |
| Streamlit kept as a reference | Done | `app.py`, not deployed |
| Security limits | Done | Rate limit, size limits, CSP, read-only container, capability drop |
| Docker, Compose, health check, restart policy, logging, limits | Done | `docker/studio.Dockerfile`, `compose.yaml`, `deploy/shared-host/compose.yaml` |
| Served under `/guardianswarm/` | Done | Build-time base path. Container and Caddy rehearsal |
| CI | Done (written; jobs run locally) | `.github/workflows/ci.yml`. Not run on GitHub yet: no remote exists |
| Deployment scripts, verification, rollback | Done | `deploy/shared-host/`, `scripts/verify_*.sh`, `docs/DEPLOYMENT.md` |
| Production deployment | Deferred by user request | Package ready and rehearsed locally; no server changed (`docs/DEPLOYMENT.md`) |
| Resource measurements | Done | `docs/RESOURCE_REQUIREMENTS.md`, `docs/benchmarks/`; contribution file for the shared register written outside the repo |
| Reproduction of recorded results | Done, with differences explained | EVIDENCE §4, Methodology "Reproduction check" |
| GitHub repository | Not done | Needs the owner to create the private repository and authenticate (see BUILD_STATUS.md) |
