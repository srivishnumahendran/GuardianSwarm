# Build status

As of 2026-12-22.

| Area | Status |
|---|---|
| Product implementation | **Complete.** Replay studio, training analytics, evaluation, reproduction check, model registry, learning lab, methodology, exports, light and dark themes, phone layout |
| Research verification | **Complete, with stated differences.** The held-out evaluation finished (720 of 720 episodes). 14 of 16 archived episodes and the MAPPO validation score reproduce exactly. IPPO's validation (0.1606 recorded, 0.1333 re-run) and two 12k episodes do not; likely causes are in EVIDENCE §4 |
| UI/UX | **Complete.** Reviewed in a browser on desktop and phone in both themes; axe finds no WCAG 2.2 AA violations; no console errors |
| Testing | **Passing.** See below |
| Docker readiness | **Ready.** Release image verified by 15 checks; local proxy rehearsal passed |
| GitHub | **Published privately.** https://github.com/srivishnumahendran/GuardianSwarm (private): `main` is the research baseline, `guardianswarm/dev` the studio; pull request #1 merges them and is left for the owner to merge |
| CI | GitHub Actions jobs `api`, `web`, `image` and `research` run on every push and pull request; results are on pull request #1. CI leaves out the tests that need the unpublished weights |
| Resource registration | **Contribution written, consolidation pending.** `../resource-register.d/GuardianSwarm.csv` follows the shared register's columns; the shared register itself was not edited |
| Production deployment | **DEFERRED BY USER REQUEST.** Nothing was deployed and no server was changed |

## Release

| | |
|---|---|
| Release image | `guardianswarm:d6cb92bc2e16` |
| Image ID | `sha256:a6960fc926fcee494faec2aadc098f9c71f265e8f66762374e1b5929075a9f67` |
| Built from | commit `d6cb92b`. Later commits change only documentation; `git diff d6cb92b -- $(IMAGE_INPUTS)` is empty, so the image contents are the same. Replaces `90ce7a1f3c6b` after the analytics checkbox fix found by CI |
| Archive | `outputs/release/guardianswarm-d6cb92bc2e16.tar.gz` with a SHA-256 file (local, not in Git) |
| Size, start-up, memory | 218 MB; ready in 2.8–3.3 s; 38 MiB idle, 51.5 MiB peak at 64 clients |

## Tests (2026-12-22, real data)

| Suite | Result |
|---|---|
| Original research tests (`tests/`, research image) | 69 passed |
| Server, data and lab tests (`tests_studio/`, server environment) | 100 passed, 2 skipped (need PyTorch) |
| Checkpoint scan and restricted loader (`tests_studio/`, research image) | 47 passed |
| Web unit tests (Vitest) | 37 passed |
| Type check (`tsc -b`) | clean |
| End-to-end (Playwright, desktop and phone, both themes, axe), against the release container | 55 passed |
| Release container checks (`scripts/verify_docker.sh`) | 15 passed |
| Local proxy rehearsal (shared Caddy configuration plus the route) | all checks passed |
| Dependency audit (`npm audit`, `pip-audit`) | 0 known vulnerabilities, after upgrading FastAPI/Starlette |

## What needs the owner

1. **Review and merge pull request #1** when ready.
2. **Publication permission.** The research is joint work; see [docs/PUBLICATION.md](docs/PUBLICATION.md) before
   making the repository public or deploying.
3. **Hosting decision**, when the portfolio's shared hosting is reassessed. Then follow
   [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).
